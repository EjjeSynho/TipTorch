"""
Round-trip test of the NFM calibrator bundle (`NFMCalibratorTrainer.save_calibrator` -> `NFMCalibrator`): the telemetry
scaler + imputer stored in the bundle must be the one of the dataset cache, reproduce the training telemetry vectors from the raw
MUSE telemetry (`muse_df.pickle` -> filter / reduce / scale / impute), and the loaded network must reproduce the checkpoint.

1. The bundle's `telemetry_preprocessor` state (and Cn2 grid) equals the dataset cache's one, feature names match the calibrator inputs;
   the bundle carries the telemetry resources (LGS / IRLOS archive tables, median Cn2 profile).
2. `NFMCalibrator.prepare_telemetry(raw telemetry)` reproduces the dataset telemetry vectors of every sample (atol 1e-5).
3. `NFMCalibrator.forward_prepared` reproduces the best checkpoint's network (a seed ensemble: the mean of the networks of the checkpoints
   of all its seeds), with the phase-bump column prepended to LO_coefs.
4. `NFMCalibrator.save` -> reload gives the same outputs and the same preprocessor; `inverse_transform` inverts the scaling.

Needs the dataset cache built in the run's regime (`dataset_cache/muse_STD_stars_dataset.pt`, raw frames or derotated, ~3.6 GB), `muse_df.pickle` of the STD folder and the
training outputs `best_calibrator_{bundle,checkpoint}.pth` + `best_calibrator_meta.json` in `data/weights/NFM_calibrator/`.
CPU only, ~1 min. Run from the repository root in the `TipTorch` conda env:

    python tests/test_NFM_calibrator_bundle.py [--weights-subdir NFM_calibrator] [--name best_calibrator] [--n-samples 64]
    python tests/test_NFM_calibrator_bundle.py --weights-subdir NFM_factor_calibrator --name factor_calibrator   (factor bundle)
"""

import sys
import json
import pickle
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
# sys.path.insert(0, str(REPO_ROOT / 'machine_learning'))

from tiptorch._config import project_settings, WEIGHTS_FOLDER
from data_processing.telemetry_preprocessor import TelemetryPreprocessor
from machine_learning.calibrators.NFM_calibrator import NFMCalibrator, NFMFactorCalibrator, NFMDataset, SmallCalibratorNet, load_NFM_calibrator, load_STD_dataset


def check(condition, message):
    status = 'PASS' if condition else 'FAIL'
    print(f'[{status}] {message}')
    return bool(condition)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--weights-subdir', default='NFM_calibrator')
    parser.add_argument('--name', default='best_calibrator')
    parser.add_argument('--n-samples', type=int, default=64, help='samples checked in the network / raw-telemetry tests')
    args = parser.parse_args()

    device = torch.device('cpu')
    weights_dir = WEIGHTS_FOLDER / args.weights_subdir
    std_folder = Path(project_settings['MUSE_STD_data_folder'])
    meta = json.load(open(weights_dir / f'{args.name}_meta.json'))
    bundle_path, checkpoint_path = Path(meta['bundle_path']), Path(meta['checkpoint_path'])

    bundle = torch.load(bundle_path, map_location=device, weights_only=False)
    # The dataset cache of the regime the calibrator was trained in
    dataset = load_STD_dataset(bundle['training_config']['derotated_PSFs'])
    calibrator = load_NFM_calibrator(bundle_path, device=device)
    print(f'bundle type: {type(calibrator).__name__}')
    results = []

    # 1. Preprocessor of the bundle vs. the dataset cache
    cache_state  = dataset.telemetry_preprocessor
    bundle_state = bundle['telemetry_preprocessor']
    same = all(
        (np.array_equal(np.asarray(cache_state[k]), np.asarray(bundle_state[k])) if k != 'meta' else cache_state[k] == bundle_state[k])
        for k in cache_state
    )
    results.append(check(same, 'bundle preprocessor state == dataset cache preprocessor state'))
    results.append(check(list(calibrator.features) == list(dataset.features) == list(bundle['input_feature_names']),
                         f'feature names of the preprocessor, the dataset and the bundle match ({len(dataset.features)} features)'))
    if dataset.Cn2_grid is not None: # grid Cn2 features: the Cn2 grid of the features goes into the bundle
        same_grid = bundle['Cn2_grid'] is not None and all(np.allclose(np.asarray(dataset.Cn2_grid[k]), np.asarray(bundle['Cn2_grid'][k])) for k in dataset.Cn2_grid)
        results.append(check(same_grid and calibrator.Cn2_binning == 'grid', f'bundle carries the Cn2 grid of the dataset cache ({calibrator.Cn2_grid})'))
    else:
        results.append(check(calibrator.Cn2_binning == 'kmeans' and bundle['Cn2_grid'] is None, 'K-means Cn2 features: the bundle has no Cn2 grid'))
    # The telemetry resources of the distributed bundle (data_processing/NFM_bundle.py, stage 1): the bundle alone processes new data
    results.append(check(sorted(bundle.get('archive_telemetry', {})) == ['IRLOS_regimes', 'LGS_flux', 'LGS_slopes'] and bundle.get('median_Cn2_profile') is not None,
                         'bundle carries the LGS / IRLOS archive tables and the median Cn2 profile'))

    # 2. Raw telemetry -> prepared vectors reproduces the dataset
    rng = np.random.default_rng(0)
    pos = np.sort(rng.choice(len(dataset), size=min(args.n_samples, len(dataset)), replace=False))
    ids = dataset.sample_ids[pos]
    
    with open(std_folder / 'muse_df.pickle', 'rb') as fh:
        muse_df = pickle.load(fh)
        
    prepared = calibrator.prepare_telemetry(muse_df.loc[ids].copy())
    stored = torch.stack([dataset[int(i)][1] for i in pos]).to(device)
    err = (prepared - stored).abs().max().item()
    results.append(check(err < 1e-5, f'prepare_telemetry(raw muse_df) reproduces the dataset telemetry vectors (max |diff| = {err:.2e})'))

    # 3. Network of the bundle vs. the checkpoint
    # A seed ensemble: the checkpoints of the extra seeds are next to the one of the first seed, the bundle averages the networks
    ensemble = meta.get('ensemble')
    checkpoint_paths = [checkpoint_path] + [checkpoint_path.with_name(f'{args.name}_seed{seed}_checkpoint.pth') for seed in (ensemble['seeds'][1:] if ensemble else [])]
    results.append(check(bundle.get('N_members', 1) == len(checkpoint_paths), f"bundle holds {bundle.get('N_members', 1)} network(s), the run has {len(checkpoint_paths)}"))
    y_members = []
    for path in checkpoint_paths:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        net = SmallCalibratorNet(**bundle['net_arch']).to(device)
        net.load_state_dict(ckpt['calibrator_state_dict'])
        net.eval()
        with torch.no_grad():
            y_members.append(net(stored))
    y_ckpt = torch.stack(y_members).mean(dim=0) if len(y_members) > 1 else y_members[0]
    with torch.no_grad():
        x_pred = calibrator.forward_prepared(stored)
        y_bundle = calibrator.net(stored)
    err = (y_ckpt - y_bundle).abs().max().item()
    results.append(check(err == 0.0, f'bundle network == best checkpoint network{"s, averaged" if len(y_members) > 1 else ""} (max |diff| = {err:.2e})'))
    with torch.no_grad():
        x_pred_ckpt = calibrator._params_from_pred(y_ckpt, stored)
    err = max((x_pred[k][:, 1:] if k == 'LO_coefs' else x_pred[k]).sub(x_pred_ckpt[k]).abs().max().item() for k in x_pred_ckpt)
    results.append(check(err == 0.0, f'forward_prepared reproduces the parameters of the checkpoint network (max |diff| = {err:.2e})'))
    n_LO = bundle['LO_modes_max'] - 1
    results.append(check('LO_coefs' in x_pred and x_pred['LO_coefs'].shape == (len(pos), n_LO) and torch.all(x_pred['LO_coefs'][:, 0] == 0),
                         f'forward_prepared prepends the zero phase-bump column: LO_coefs {tuple(x_pred["LO_coefs"].shape)}'))
    results.append(check(list(bundle['output_feature_names']) == list(calibrator.outputs_transformer.slices.keys()),
                         'outputs transformer slices match the stored output names'))
    if isinstance(calibrator, NFMFactorCalibrator):
        P = calibrator.parameterization
        results.append(check(set(P.optimized_shared_keys) == set(calibrator.consts) and all(k in P.slices for k in P.factor_keys + P.direct_keys),
                             f'factor bundle: parameterization and optimized shared values (predicted {P.direct_keys} / factor {P.factor_keys} / '
                             f'optimized shared {P.optimized_shared_keys})'))
        # The network outputs only the predicted and factor keys, the optimized shared keys are the same for all samples
        results.append(check(bundle['net_arch']['n_outputs'] == P.N_net and set(P.net_slices) == set(P.factor_keys + P.direct_keys),
                             f'factor bundle: {P.N_net} network outputs, the predicted and factor keys only'))
        spread = max(((x_pred[k][:, 1:] if k == 'LO_coefs' else x_pred[k]).reshape(len(pos), -1).std(dim=0).max().item() for k in P.optimized_shared_keys), default=0.0)
        results.append(check(spread == 0.0, f'factor bundle: the optimized shared keys {P.optimized_shared_keys} are the same for every sample'))
        base = P.base_values(stored)
        results.append(check(all(torch.isfinite(v).all() for v in base.values()) and bool((base['Cn2_weights'].sum(-1) - 1).abs().max() < 1e-5),
                             'factor bundle: telemetry base values are finite, Cn2 profile normalized'))

    # 4. save -> reload round trip and the inverse scaling
    with tempfile.TemporaryDirectory() as tmp:
        rt_path = calibrator.save(Path(tmp) / 'bundle_roundtrip.pth', note='round-trip test')
        reloaded = NFMCalibrator(rt_path, device=device)
        with torch.no_grad():
            err = (reloaded.net(stored) - y_bundle).abs().max().item()
        rt_state = torch.load(rt_path, map_location=device, weights_only=False)
        same_pre = all(
            (np.array_equal(np.asarray(bundle_state[k]), np.asarray(rt_state['telemetry_preprocessor'][k])) if k != 'meta' else True)
            for k in bundle_state
        )
        results.append(check(err == 0.0 and same_pre and rt_state.get('fine_tuning') == {'note': 'round-trip test'},
                             'NFMCalibrator.save -> reload keeps the network, the preprocessor and the metadata'))
    physical = calibrator.telemetry_preprocessor.inverse_transform(stored.numpy())
    rescaled = calibrator.telemetry_preprocessor.scale_features(physical)
    err = np.abs(rescaled - stored.numpy()).max()
    results.append(check(err < 1e-4, f'inverse_transform -> scale_features round trip (max |diff| = {err:.2e})'))

    n_fail = results.count(False)
    print(f'\n{len(results) - n_fail} / {len(results)} checks passed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
