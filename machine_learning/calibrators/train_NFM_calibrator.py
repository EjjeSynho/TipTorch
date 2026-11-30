#%%
try:
    ipy = get_ipython()
    if ipy:
        ipy.run_line_magic('reload_ext', 'autoreload')
        ipy.run_line_magic('autoreload', '2')
except NameError:
    pass

import os
import sys
import json
import random
import logging
import argparse
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
from copy import deepcopy
from pathlib import Path
from datetime import datetime

# machine_learning/ on sys.path (the `calibrators` package), from a script or from IPython cells
_here = Path(__file__).resolve().parent if '__file__' in dir() else Path.cwd().resolve()
sys.path.insert(0, str(next((p for p in (_here, *_here.parents) if (p / 'calibrators').is_dir()), _here / 'machine_learning')))
from tiptorch._config import *
from calibrators.NFM_calibrator import NFMDataset, CalibratorEnsemble, ensemble_state_dict, build_NFM_trainer, release_gpu_memory, load_STD_dataset, CONFIGS_FOLDER
from data_processing.NFM_bundle import install_calibrator

# ── JSON config ───────────────────────────────────────────────────────────────
# All training settings live in a JSON file of calibrators/configs/, passed with --config: NFM_calibrator_config.json (direct calibrator,
# the default) or NFM_factor_calibrator_config.json (factor calibrator). The file is used as is, there are no defaults in this script; the
# validation / ablation / comparison scripts take the same file to rebuild the identical setup and find the run's weights.
# Sections:
#   name, weights_subdir      run name and weights folder (WEIGHTS_FOLDER / weights_subdir / name_*): checkpoint, split, meta, bundle
#   derotated_PSFs            derotated STD-star PSFs (configs with PupilAngle 0) or raw frames (the PSF model rotates per OB), both in muse_STD_stars_dataset.pt;
#                             must match the regime of the fits (STD_fitter.py DEROTATE_PSF) and of the dataset cache (create_STD_dataset.py)
#   model                     PSF model (build_PSF_model). The fits the pretraining targets come from use the anisotropic jitter (J_ctrl
#                             stretched by J_aniso along J_angle) and the image-frame wing (wing_frac_ctrl per star), see STD_fitter.py:
#                             ANISOTROPIC_JITTER, WING_KERNEL. A regime the fits do not have gets neutral pretraining targets (pretrain warns).
#                             The default config has both off although the fits have them: with both, the calibrator is better on the standard stars
#                             (validation loss 0.341 against 0.355) but 0.5-4 points worse in peak error on the ω Cen cubes (seed ensembles,
#                             which themselves differ by ~2 points between trainings; 2026-11-30,
#                             agents/execplans/nfm-calibrator-regression-execplan.md). To turn them on again: the two flags,
#                             J_aniso and wing_frac_ctrl among the predicted keys, J_angle / wing_width / wing_width_t / wing_angle
#                             among the fitted shared keys
#   calibrator                type "direct" (absolute parameters) or "factor", hidden_dim, dropout_rate, and what the calibrator does with the
#                             inputs of the PSF model, in non-overlapping key groups (KEY_GROUPS in NFM_calibrator.py):
#                             predicted_keys         predicted per sample by the network, directly
#                             factor_keys            predicted per sample by the network as a factor on a telemetry-derived baseline (factor
#                                                    calibrator; r0, L0, wind_speed_single, Cn2_weights)
#                             optimized_shared_keys  one value for all samples, starting from the median of the training fits and trained
#                                                    together with the network, not predicted (factor calibrator, e.g. J_aniso / J_angle)
#                             fitted_keys            per sample, the values of the fitted dataset, not optimized (the astrometry dx_ctrl / dy_ctrl)
#                             fitted_shared_keys     one value for all samples set in the PSF model, the median of the training fits, not
#                                                    optimized (e.g. the wing shape wing_width / wing_width_t / wing_angle)
#                             Every other input is left to the PSF model: its own values, from the config of the batch or its defaults.
#   trainer                   learning rate, epochs / patience of the pretraining (on the standardized fits) and the training, NaN recovery
#                             lambda_step: 1 runs the PSF model at all wavelengths at once (~52 GB of GPU memory for batches of 16), N > 1 in
#                             N interleaved wavelength subsets, one at a time (~20 GB for 3; same loss and gradients, see
#                             tests/test_lambda_sets_equivalence.py)
#   loss                      PSF loss, see NFMCalibratorTrainer / BalancedPSFLoss. "balanced" (asinh-compressed, radially weighted, with the linear
#                             MSE term mse_weight restoring the peak and the per-wavelength peak_weight term) is also the fitter's loss: keep its
#                             parameters equal to PSF_LOSS_CFG in STD_fitter.py. r_max = 40: beyond it the model's seeing halo is systematically
#                             25-35 % fainter than the data (ratio 0.74 at 40-60 px, 0.64 at 60-85 px) and fitting it there degrades the AO-corrected
#                             halo and the core (analysis/analyze_halo_deficit.py, 2026-10-14). "legacy" is the linear MSE + MAE loss used before,
#                             without parameters: the BalancedPSFLoss parameters and legacy_weight (the legacy term added to it) are "balanced" only.
#                             Both: LO_sign_penalty

#   ensemble                  optional seed ensemble (direct calibrator): with "enabled", the network is trained again from scratch for every
#                             seed of "extra_seeds" and the bundle holds all the networks, their outputs averaged by NFMCalibrator
#                             (CalibratorEnsemble). Single runs differ by the seed as much as by the training regime; the ensemble has the
#                             mean ω Cen accuracy of its members and a ~3 % lower validation loss than any of them, for N times the training
#   tune, kfold*, difficulty* optional fine-tuning of a few parameters and the k-fold difficulty weighting; max_train_samples: data ablation

DEFAULT_CONFIG = 'NFM_calibrator_config.json'

_parser = argparse.ArgumentParser(description="Train NFM Calibrator")
_parser.add_argument('--config', type=str, default=str(CONFIGS_FOLDER / DEFAULT_CONFIG), help=f'JSON training config (default: calibrators/configs/{DEFAULT_CONFIG})')
_parser.add_argument('--device', type=str, default=None, help="Torch device, e.g. 'cuda:1' (default: the one of project_config.json)")
_parser.add_argument('--install', action='store_true', help='install the trained calibrator into the distributed bundle (data_processing/NFM_bundle.py, stage 3)')

try:
    _cli      = _parser.parse_args()
    _cfg_path = Path(_cli.config)
    INSTALL   = _cli.install
    if _cli.device:
        default_device = torch.device(_cli.device) # overrides the project setting for this run only

except SystemExit: # IPython: the kernel's own arguments are not ours, take the default config
    _cfg_path = CONFIGS_FOLDER / DEFAULT_CONFIG
    INSTALL   = False # set to True to install the trained calibrator into the distributed bundle

if not _cfg_path.exists():
    raise FileNotFoundError(f"Training config not found: {_cfg_path}")

with open(_cfg_path) as _f:
    cfg = json.load(_f)


# ── Paths ─────────────────────────────────────────────────────────────────────
MUSE_DATA_FOLDER  = Path(project_settings["MUSE_data_folder"])
STD_FOLDER        = Path(project_settings["MUSE_STD_data_folder"])
DATASET_CACHE     = STD_FOLDER / 'dataset_cache'
WEIGHTS_DIR_CALIB = WEIGHTS_FOLDER / cfg["weights_subdir"]
BEST_CALIB_PATH   = WEIGHTS_DIR_CALIB / f'{cfg["name"]}_checkpoint.pth'

# ── Logging ───────────────────────────────────────────────────────────────────
log_dir = DATA_FOLDER / 'logs' # the data folder of project_config.json, independent of the working directory
log_dir.mkdir(parents=True, exist_ok=True)
log_filename = log_dir / f'training_NFM_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

logging.basicConfig(
    level=logging.DEBUG if cfg["debug"] else logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[logging.FileHandler(log_filename), logging.StreamHandler(sys.stdout)],
    force=True,
)
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('PIL').setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
logger.info(f"Log file: {log_filename}")

logger.info(f"Config loaded from: {_cfg_path}")

# ── Reproducibility ───────────────────────────────────────────────────────────
# Seeds the network initialization, the batch order and the dropout masks, so that runs differing only in the config (e.g. the
# loss) are comparable. The train/val split does not depend on it: it is stored in the dataset cache.
random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
logger.info(f"Seed: {cfg['seed']}")


#%%
# Derotated PSFs (the regime of the existing fits and weights) or raw frames with the per-sample pupil angles, see create_STD_dataset.py
dataset     = load_STD_dataset(cfg["derotated_PSFs"])
N_wvl_total = dataset.C
logger.info(f"Dataset loaded: {len(dataset)} samples, PSF cubes ({dataset.C}, {dataset.H}, {dataset.W}), {'derotated PSFs' if dataset.derotated else 'raw frames (per-OB pupil rotation)'}")

#%%
# PSF model, calibrator network (direct or factor, see cfg["calibrator"]["type"]), outputs transformer and trainer
# When continuing training from existing weights, start with a smaller learning rate than a fresh run to avoid disrupting
# the already-converged calibrator.
trainer_lr = 2.5e-3 if cfg["continue_training"] else cfg["trainer"]["lr"]

if 'PSF_model' in locals():
    del PSF_model

PSF_model, calibrator, outputs_transformer, trainer = build_NFM_trainer(
    cfg         = {**cfg, "trainer": {**cfg["trainer"], "lr": trainer_lr}},
    dataset     = dataset,
    device      = default_device,
    weights_dir = WEIGHTS_DIR_CALIB, # keep split / pretrain / meta / bundle next to the checkpoint
    seed        = cfg["seed"],
)
release_gpu_memory(sync=True)
print(PSF_model.inputs_manager)

N_outputs  = outputs_transformer.get_stacked_size()
N_features = len(dataset.features)
print(f"Calibrator ({trainer.calibrator_type}): {N_features} inputs -> {trainer.N_net_outputs} network outputs ({N_outputs} model parameters)")

# Build readable output names from the transformer
output_names = []
for param_name, slc in outputs_transformer.slices.items():
    width = slc.stop - slc.start
    if width == 1:
        output_names.append(param_name)
    else:
        output_names.extend([f"{param_name}[{i}]" for i in range(width)])

# The trainer takes the train/val split stored in the dataset cache (grouped by acquisition time)
logger.info(f"Split: {len(trainer.train_idx)} train / {len(trainer.val_idx)} val "
            f"({'stored in the dataset cache' if dataset.train_idx is not None else 'random, dataset cache has no split'})")

# Persist the train/val split so the validation script can reproduce it exactly
_split_path = trainer.weights_dir / f'{cfg["name"]}_split.npz'

# ── Optional training-set subsampling (data-ablation experiments) ─────────────
_max_n = cfg["max_train_samples"]
if _max_n is not None and _max_n < len(trainer.train_idx):
    _rng_sub = np.random.default_rng(cfg["trainer"]["random_state"])
    _n_train_full = len(trainer.train_idx)
    trainer.train_idx    = _rng_sub.choice(trainer.train_idx, size=int(_max_n), replace=False)
    trainer.train_loader = trainer._make_loader(trainer.train_idx, shuffle=True)
    logger.info(f"Training subset: {len(trainer.train_idx)} / {_n_train_full} training samples (max_train_samples={_max_n})")

# Sample IDs are stored as well, so that the validation can detect if the dataset cache was regenerated since training
np.savez(
    _split_path,
    train_idx = trainer.train_idx,
    val_idx   = trainer.val_idx,
    train_ids = dataset.sample_ids[trainer.train_idx],
    val_ids   = dataset.sample_ids[trainer.val_idx],
)
logger.info(f"Dataset split saved -> {_split_path}")

#%% ===========================  Pretraining ==================================================
# The pretraining does not depend on the PSF loss, so runs that compare losses can start from the same warm start (reuse_pretrain)
pretrain_path = trainer.weights_dir / 'pretrain_weights.pth'

if pretrain_path.exists() and (cfg["continue_training"] or cfg["reuse_pretrain"]):
    calibrator.load_state_dict(torch.load(pretrain_path, map_location=default_device))
    logger.info(f"Loaded pretrain weights from {pretrain_path}")
else:
    trainer.pretrain(
        num_epochs  = cfg["trainer"]["pretrain_epochs"],
        patience    = cfg["trainer"]["pretrain_patience"],
        save_path   = pretrain_path,
    )

release_gpu_memory(sync=True)

val_loss_pretrain = trainer.validate()
logger.info(f"Post-pretrain validation loss: {val_loss_pretrain:.6f}")

#%% ======================== Main training ========================================
if cfg["continue_training"] and BEST_CALIB_PATH.exists():
    trainer.load_checkpoint(BEST_CALIB_PATH)
    # The loaded optimizer state carries the learning rate of the checkpointed epoch; restore the intended one
    for _pg in trainer.optimizer.param_groups[:1]:
        _pg['lr'] = trainer_lr

BASE_STATE     = deepcopy(calibrator.state_dict())
sample_weights = None

if cfg["run_kfold_difficulty"]:
    sample_weights = trainer.run_kfold_difficulty_weighting(
        base_indices       = trainer.train_idx,
        initial_state_dict = BASE_STATE,
        n_splits           = cfg["kfolds"],
        fold_epochs        = cfg["kfold_epochs"],
        fold_patience      = cfg["kfold_patience"],
        alpha              = cfg["difficulty_alpha"],
        clip               = (cfg["difficulty_clip_min"], cfg["difficulty_clip_max"]),
    )

#%% ======================== Main training ========================================
# Back up previous best checkpoint before overwriting
if BEST_CALIB_PATH.exists():
    os.rename(BEST_CALIB_PATH, BEST_CALIB_PATH.with_name(BEST_CALIB_PATH.stem + '_backup.pth'))

train_losses, val_losses = trainer.train(
    num_epochs         = cfg["trainer"]["num_epochs"],
    patience           = cfg["trainer"]["patience"],
    nan_recovery       = cfg["trainer"]["nan_recovery"],
    max_nan_recoveries = cfg["trainer"]["max_nan_recoveries"],
    sample_weights     = sample_weights,
    checkpoint_path    = BEST_CALIB_PATH,
)

release_gpu_memory()
logger.info(f"Training done. Final train={train_losses[-1]:.6f} val={val_losses[-1]:.6f} best={min(val_losses):.6f}")

# Remove per-epoch checkpoint files to keep the directory tidy
def _cleanup_epoch_checkpoints(directory: Path) -> None:
    files = sorted(directory.glob('checkpoint_epoch_*.pth'))
    for f in files:
        f.unlink()
    if files:
        logger.info(f"Cleaned up {len(files)} epoch checkpoint(s) from {directory.name}/")

_cleanup_epoch_checkpoints(trainer.weights_dir)
_kfold_dir = trainer.weights_dir / 'kfold_difficulty'

if _kfold_dir.exists():
    _cleanup_epoch_checkpoints(_kfold_dir)

#%% ======================== Seed ensemble (optional) ================================
# The networks of the extra seeds: the same split, PSF model, pretraining targets and sample weights as the run above, another network
# initialization, batch order and dropout masks. Always trained from scratch (continue_training / reuse_pretrain are for the run above).
member_states   = [deepcopy(calibrator.state_dict())] # the run above, its best checkpoint loaded
member_val_loss = [float(min(val_losses))]
ensemble_meta   = None

if cfg["ensemble"]["enabled"]:
    if trainer.calibrator_type != 'direct':
        raise ValueError("Seed ensembles are for the direct calibrator only: the factor one has shared values optimized per run")

    for _seed in cfg["ensemble"]["extra_seeds"]:
        logger.info(f"Ensemble member {len(member_states) + 1} / {len(cfg['ensemble']['extra_seeds']) + 1}, seed {_seed}")
        random.seed(_seed); np.random.seed(_seed); torch.manual_seed(_seed)
        calibrator._initialize_weights()
        trainer.lr = cfg["trainer"]["lr"]
        trainer.optimizer, trainer.scheduler = trainer._make_optimizer()

        trainer.pretrain(
            num_epochs = cfg["trainer"]["pretrain_epochs"],
            patience   = cfg["trainer"]["pretrain_patience"],
            save_path  = trainer.weights_dir / f'pretrain_weights_seed{_seed}.pth',
        )
        _, _val_losses = trainer.train(
            num_epochs         = cfg["trainer"]["num_epochs"],
            patience           = cfg["trainer"]["patience"],
            nan_recovery       = cfg["trainer"]["nan_recovery"],
            max_nan_recoveries = cfg["trainer"]["max_nan_recoveries"],
            sample_weights     = sample_weights,
            checkpoint_path    = WEIGHTS_DIR_CALIB / f'{cfg["name"]}_seed{_seed}_checkpoint.pth',
        )
        member_states.append(deepcopy(calibrator.state_dict()))
        member_val_loss.append(float(min(_val_losses)))
        _cleanup_epoch_checkpoints(trainer.weights_dir)
        release_gpu_memory()

    # Validation loss of the averaged networks; the trainer keeps the network of the run above (its checkpoint) afterwards
    trainer.calibrator = CalibratorEnsemble([deepcopy(calibrator) for _ in member_states]).to(default_device)
    trainer.calibrator.load_state_dict(ensemble_state_dict(member_states))
    ensemble_val_loss  = trainer.validate()
    trainer.calibrator = calibrator
    calibrator.load_state_dict(member_states[0])

    ensemble_meta = {"seeds": [cfg["seed"], *cfg["ensemble"]["extra_seeds"]], "member_best_val_losses": member_val_loss, "val_loss": float(ensemble_val_loss)}
    logger.info(f"Ensemble of {len(member_states)} networks: val={ensemble_val_loss:.6f} (members: {', '.join(f'{v:.6f}' for v in member_val_loss)})")

# ── Save post-training metadata ───────────────────────────────────────────────
_meta = {
    "name":                  cfg["name"],
    "calibrator_type":       trainer.calibrator_type,
    "checkpoint_path":       str(BEST_CALIB_PATH),
    "split_path":            str(_split_path),
    "bundle_path":           str(trainer.weights_dir / f'{cfg["name"]}_bundle.pth'),
    "output_names":          output_names,
    "input_feature_names":   dataset.features,
    "N_outputs":             N_outputs,
    "N_features":            N_features,
    "N_wvl_total":           N_wvl_total,
    "training_completed_at": datetime.now().isoformat(timespec='seconds'),
    "final_train_loss":      float(train_losses[-1]),
    "final_val_loss":        float(val_losses[-1]),
    "best_val_loss":         float(min(val_losses)),
    "ensemble":              ensemble_meta, # seed ensemble: seeds, best validation loss of every network and of their average
    "tuned_params":          None,
    "config":                cfg, # the resolved training config: the validation rebuilds the trainer from it, not from the config file
}
_meta_path = trainer.weights_dir / f'{cfg["name"]}_meta.json'

with open(_meta_path, 'w') as _f:
    json.dump(_meta, _f, indent=2)

logger.info(f"Training metadata saved -> {_meta_path}")

# Export the bundle here, before the non-interactive exit below: otherwise CLI runs leave a stale bundle from a
# previous run, which NFMCalibrator (e.g. the ETC validation) would then load instead of the new checkpoint.
trainer.save_calibrator(Path(_meta['bundle_path']), member_states=member_states)

# Stage 3 of the distributed bundle: the run bundle carries the telemetry resources of stages 1-2 and the trained calibrator
if INSTALL:
    install_calibrator(Path(_meta['bundle_path']))

# Quit here if not run with IPython (e.g. from command line)
if not (hasattr(sys, 'ps1') or sys.flags.interactive):
    logger.info("Non-interactive environment detected. Exiting after training.")
    sys.exit(0)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(train_losses, label='Train')
ax.plot(val_losses, label='Val')
ax.set(xlabel='Epoch', ylabel='Loss', title='Training Losses')
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()

#%%
# Optional fine-tuning — controlled by cfg["tune"]["enabled"]
if cfg["tune"]["enabled"]:
    trainer.tune_calibrator(
        tuned_params = cfg["tune"]["params"],
        num_epochs   = cfg["tune"]["num_epochs"],
        lr           = cfg["tune"]["lr"],
    )
    _meta["tuned_params"] = cfg["tune"]["params"]

    with open(_meta_path, 'w') as _f:
        json.dump(_meta, _f, indent=2)

    logger.info(f"Post-tune metadata updated -> {_meta_path}")
    trainer.save_calibrator(Path(_meta['bundle_path']), member_states=[calibrator.state_dict(), *member_states[1:]]) # the tuned network first
    
    if INSTALL:
        install_calibrator(Path(_meta['bundle_path']))

# %%
