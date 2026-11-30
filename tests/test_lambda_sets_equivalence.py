"""
Wavelength sets of the NFM calibrator trainer (`trainer.lambda_step` of the calibrator config) against the full pass.

With lambda_step > 1 the PSF model runs on interleaved wavelength subsets, one at a time, to limit the GPU memory. The loss and its
gradients must not depend on it:
  - backward_batch with 1, 2 and 3 sets gives the loss and the network gradients of the direct full pass (one network pass, same
    dropout mask),
  - the validation loss is the same for 1, 2 and 3 sets,
  - the peak memory of a training batch drops with the number of sets (printed).

Requires the dataset cache of the default config's regime, the installed NFM calibrator bundle and a GPU with ~15 GB free (batches
of 4 samples), ~3 min. Uses the checkpoint of the installed run when it exists (a trained network), a freshly initialized one otherwise.
Run:  python tests/test_lambda_sets_equivalence.py [cuda:N]
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from machine_learning.calibrators.NFM_calibrator import DATA_FOLDER, build_NFM_trainer, release_gpu_memory, load_STD_dataset

device = torch.device(sys.argv[1]) if len(sys.argv) > 1 else torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)

cfg = json.load(open(ROOT / 'machine_learning/calibrators/configs/NFM_calibrator_config.json'))
cfg['batch_size'] = 4
cfg['trainer']['lambda_step'] = 1

dataset = load_STD_dataset(cfg['derotated_PSFs'])
PSF_model, calibrator, outputs_transformer, trainer = build_NFM_trainer(cfg, dataset, device, weights_dir=Path(__file__).resolve().parent / '_lambda_sets_weights',
                                                                         seed=cfg['seed'])
checkpoint = DATA_FOLDER / 'weights' / cfg['weights_subdir'] / f"{cfg['name']}_checkpoint.pth"
if checkpoint.exists():
    trainer.load_checkpoint(checkpoint, load_optimizer=False)
release_gpu_memory()

nominal = trainer.train_idx[np.asarray(dataset.kc_group)[trainer.train_idx] == 0]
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

val_subset = trainer.val_idx[np.asarray(dataset.kc_group)[trainer.val_idx] == 0][:8]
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

print(f"\n{sum(results)} / {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
