"""
The NFM calibrator trainer on the real dataset cache, built from the default (direct) calibrator config with batches of 4 samples and
the network of the installed run when its checkpoint exists (a freshly initialized one otherwise).

k_c groups: the dataset cache carries the samples flagged 'k_c mismatch' (k_c group / fraction and the scaled DM pitch of their
configs, stored by build_dataset_cache); the trainer is evaluated on a mixed subset:
  - every batch holds a single k_c group (KcGroupBatchSampler) and the configs merge without error,
  - run_model rebuilds the model grids (Update(grids=True)) exactly when the k_c of the batch changes, and the model's k_c follows
    the batch's group,
  - after a switch from the nominal k_c to a mismatched batch, the rebuilt model gives the PSFs of a model built from that batch's
    configs (same inputs),
  - the validation loss is finite and a backward pass through a mismatched batch gives finite gradients.

Wavelength sets (`trainer.lambda_step`): with lambda_step > 1 the PSF model runs on interleaved wavelength subsets, one at a time, to
limit the GPU memory. The loss and its gradients must not depend on it:
  - backward_batch with 1, 2 and 3 sets gives the loss and the network gradients of the direct full pass (one network pass, same
    dropout mask),
  - the validation loss is the same for 1, 2 and 3 sets,
  - the peak memory of a training batch drops with the number of sets.

Requires the dataset cache of the config's regime (muse_STD_stars_dataset.pt for raw frames, ~3.6 GB) and a GPU with ~15 GB free, ~5 min.
Run:  python tests/test_NFM_trainer.py [cuda:N]
"""
import sys, json, tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from _common import ROOT, check, finish
sys.path.insert(0, str(ROOT / 'datasets' / 'MUSE_STD_dataset'))

from tiptorch._config import WEIGHTS_FOLDER
from STD_dataset_utils import kc_fraction_from_config
from machine_learning.calibrators.NFM_calibrator import build_NFM_trainer, build_PSF_model, release_gpu_memory, load_STD_dataset

device = torch.device(sys.argv[1]) if len(sys.argv) > 1 else torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

cfg = json.load(open(ROOT / 'machine_learning/calibrators/configs/NFM_calibrator_config.json'))
cfg['batch_size'] = 4
cfg['trainer']['lambda_step'] = 1

dataset = load_STD_dataset(cfg['derotated_PSFs'])
groups = np.asarray(dataset.kc_group)
print('k_c groups in the cache:', {int(g): int(n) for g, n in zip(*np.unique(groups, return_counts=True))})
check('the cache holds mismatched samples of several k_c groups', len(np.unique(groups)) >= 3)
check('configs of the flagged samples carry the scaled pitch',
      all(np.isclose(kc_fraction_from_config(dataset.configs[i]), dataset.kc_fraction[i], atol=1e-6) for i in np.flatnonzero(groups > 0)))

weights_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
PSF_model, calibrator, outputs_transformer, trainer = build_NFM_trainer(cfg, dataset, device, weights_dir=weights_dir.name, seed=cfg['seed'])
checkpoint = WEIGHTS_FOLDER / cfg['weights_subdir'] / f"{cfg['name']}_checkpoint.pth"
if checkpoint.exists():
    trainer.load_checkpoint(checkpoint, load_optimizer=False)
print(f"network: {checkpoint if checkpoint.exists() else 'freshly initialized'}")
release_gpu_memory()
kc_nominal = float(PSF_model.model.kc)
check('trainer built from a single-k_c representative batch', np.isclose(kc_nominal, 1.0 / (2 * 0.22), rtol=1e-6), f'k_c = {kc_nominal:.4f} 1/m')
print(trainer._kc_groups_summary())


# ── k_c groups ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Mixed subset: a few nominal samples and all the mismatched ones; count the grid rebuilds and the model k_c per batch
rng = np.random.default_rng(0)
subset = np.concatenate([rng.choice(np.flatnonzero(groups == 0), size=20, replace=False), np.flatnonzero(groups > 0)])
loader = trainer._make_loader(subset, shuffle=True)

model = trainer.PSF_model.model
n_grid_updates, kc_per_batch, groups_per_batch = [0], [], []
_orig_update, _orig_run_model = model.Update, trainer.run_model
def _counting_update(*args, **kwargs):
    if kwargs.get('grids', False): n_grid_updates[0] += 1
    return _orig_update(*args, **kwargs)
def _recording_run_model(x_dict, config, idx, lambda_ids):
    out = _orig_run_model(x_dict, config, idx, lambda_ids)
    kc_per_batch.append(float(model.kc)); groups_per_batch.append(set(groups[idx.cpu().numpy()].tolist()))
    return out
model.Update, trainer.run_model = _counting_update, _recording_run_model

with torch.no_grad():
    val_loss = trainer.validate(loader=loader)
check('validation over the mixed subset runs and gives a finite loss', np.isfinite(val_loss), f'loss {val_loss:.4f}, {len(loader)} batches')
check('every batch holds one k_c group', all(len(g) == 1 for g in groups_per_batch), f'{len(groups_per_batch)} run_model calls')
expected_kc = [kc_nominal * float(np.mean(dataset.kc_fraction[groups == next(iter(g))])) for g in groups_per_batch]
check('the model k_c follows the k_c group of every batch', np.allclose(kc_per_batch, expected_kc, rtol=1e-6),
      f'k_c per batch {np.round(np.unique(kc_per_batch), 4).tolist()}')
switches = sum(1 for a, b in zip(kc_per_batch[:-1], kc_per_batch[1:]) if abs(a - b) > 1e-9) + (1 if abs(kc_per_batch[0] - kc_nominal) > 1e-9 else 0)
check('the grids are rebuilt exactly when the k_c changes', n_grid_updates[0] == switches, f'{n_grid_updates[0]} rebuilds for {switches} k_c switches')
model.Update, trainer.run_model = _orig_update, _orig_run_model

# Backward pass through a mismatched batch
trainer.calibrator.train()
PSF_data_b, tel_b, fit_b, config_b, idxs_b = next(iter(trainer._make_loader(np.flatnonzero(groups == groups.max()), shuffle=False)))
x_pred, x_dict = trainer._predict(tel_b)
lambda_ids = trainer.lambda_id_sets[0]
loss = trainer.loss_fn(PSF_data_b[:, lambda_ids, ...], trainer.run_model(x_dict, config_b, idxs_b, lambda_ids), x_dict)
loss = loss.mean() if loss.dim() > 0 else loss
trainer.calibrator.zero_grad(); loss.backward()
grads_ok = all(torch.isfinite(p.grad).all().item() for p in trainer.calibrator.parameters() if p.grad is not None)
check('backward pass through a mismatched batch: finite loss and gradients', np.isfinite(loss.item()) and grads_ok, f'loss {loss.item():.4f}, batch of {len(idxs_b)}')
del PSF_data_b, tel_b, fit_b, config_b, idxs_b, x_pred, x_dict, loss
trainer.calibrator.zero_grad(set_to_none=True)
release_gpu_memory()

# What the rebuilds rebuild: after a switch from the nominal k_c to the one of a mismatched batch, the trainer's model gives the PSFs of a
# model built from that batch's configs, for the inputs run_model passes
class _Recorder:
    ''' The trainer's PSF model, recording the inputs run_model passes to it '''
    def __init__(self, inner): self.inner, self.x_dict = inner, None
    def __getattr__(self, name): return getattr(self.inner, name)
    def __call__(self, x_dict, **kwargs):
        self.x_dict = {k: v.detach().clone() for k, v in x_dict.items()}
        return self.inner(x_dict, **kwargs)

trainer.calibrator.eval()
with torch.no_grad():
    _, tel_b, _, config_b, idxs_b = next(iter(trainer._make_loader(np.flatnonzero(groups == 0), shuffle=False)))
    trainer.run_model(trainer._predict(tel_b)[1], config_b, idxs_b, lambda_ids) # back to the nominal k_c
    _, tel_b, _, config_b, idxs_b = next(iter(trainer._make_loader(np.flatnonzero(groups == groups.max()), shuffle=False)))
    trainer.PSF_model = _Recorder(trainer.PSF_model)
    try:
        PSF_switched = trainer.run_model(trainer._predict(tel_b)[1], config_b, idxs_b, lambda_ids)
    finally:
        recorded, trainer.PSF_model = trainer.PSF_model.x_dict, trainer.PSF_model.inner
    kc_switched = float(model.kc)
    fresh = build_PSF_model(deepcopy(config_b), cfg['model'], device)
    PSF_fresh = fresh(recorded, update_params=False)
rel = ((PSF_switched - PSF_fresh).abs().amax() / PSF_fresh.abs().amax()).item()
check('after a k_c switch the rebuilt model gives the PSFs of a model built from the batch configs',
      rel < 1e-5 and np.isclose(kc_switched, float(fresh.model.kc)) and not np.isclose(kc_switched, kc_nominal),
      f'k_c {kc_nominal:.4f} -> {kc_switched:.4f} 1/m (fresh {float(fresh.model.kc):.4f}), max |diff| / peak = {rel:.1e}')
del tel_b, config_b, idxs_b, recorded, PSF_switched, PSF_fresh, fresh
release_gpu_memory()


# ── Wavelength sets ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
nominal = trainer.train_idx[groups[trainer.train_idx] == 0]
PSF_data_b, tel_b, _, config_b, idxs_b = next(iter(trainer._make_loader(nominal[:cfg['batch_size']], shuffle=False)))
params = list(calibrator.parameters())

def gradients(backward):
    """(loss, flattened network gradients, peak memory [GB]) of one training batch; the same dropout mask every time."""
    calibrator.train()
    calibrator.zero_grad(set_to_none=True)
    release_gpu_memory()
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(0)
    loss = backward()
    peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == 'cuda' else float('nan')
    return loss, torch.cat([p.grad.flatten() for p in params]).clone(), peak

def full_pass():
    x_pred, x_dict = trainer._predict(tel_b)
    PSF_pred_b = trainer.run_model(x_dict, config_b, idxs_b, trainer.lambda_id_sets[0])
    loss = trainer.loss_fn(PSF_data_b, PSF_pred_b, x_dict)
    loss.backward()
    return loss.item()

def per_sets():
    x_pred, x_dict = trainer._predict(tel_b)
    return trainer.backward_batch(x_dict, PSF_data_b, config_b, idxs_b)

loss_ref, grad_ref, peak_ref = gradients(full_pass)
print(f"full pass: loss {loss_ref:.6f}, |grad| {grad_ref.norm():.4e}, peak memory {peak_ref:.1f} GB ({dataset.C} wavelengths, batch of {len(idxs_b)})")

val_subset = trainer.val_idx[groups[trainer.val_idx] == 0][:8]
val_losses, peaks = {}, {}
for step in (1, 2, 3):
    trainer.set_lambda_step(step)
    loss, grad, peaks[step] = gradients(per_sets)
    rel = ((grad - grad_ref).norm() / grad_ref.norm()).item()
    check(f'lambda_step {step}: loss of the full pass',      abs(loss - loss_ref) < 1e-4 * abs(loss_ref), f'{loss:.6f} against {loss_ref:.6f}')
    check(f'lambda_step {step}: gradients of the full pass', rel < 1e-3, f'relative difference {rel:.1e}, peak memory {peaks[step]:.1f} GB, '
          f'sets of {[len(ids) for ids in trainer.lambda_id_sets]} wavelengths')
    with torch.no_grad():
        val_losses[step] = trainer.validate(loader=trainer._make_loader(val_subset, shuffle=False))
    release_gpu_memory()

check('validation loss independent of lambda_step', max(abs(v - val_losses[1]) for v in val_losses.values()) < 1e-4 * abs(val_losses[1]),
      ', '.join(f'{step}: {v:.6f}' for step, v in val_losses.items()))
check('less memory with more sets', peaks[3] < peaks[2] < peaks[1], ', '.join(f'{step}: {v:.1f} GB' for step, v in peaks.items()))

weights_dir.cleanup()
finish()
