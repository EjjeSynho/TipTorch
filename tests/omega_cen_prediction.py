"""
Headless ω Cen check of the NFM calibrator: the non-interactive counterpart of development/MUSE_omega_cen.py.

For every requested cube: the PSF model is initialized from the calibrator bundle (MUSEObservation.InitSimulation), the astrometry is
fitted ('predicted') or the whole PSF model ('fitted'), the source fluxes and the background are solved, and the stacked source cut-outs
of the data and of the model are compared: peak and FWHM error per wavelength (white-light stack over the sources) and per source.

    python tests/omega_cen_prediction.py [--cubes all | name.fits ...] [--bundle path] [--mode predicted|fitted] [--device cuda:1]
                                         [--memory-limit GB]
                                         [--out results.json] [--max-peak-err 6]

Requires the ω Cen data of project_config.json (MUSE_data_folder/omega_cluster: raw_data, reduced_cubes, cached_cubes, metadata/HST_srcs_*.csv)
and a GPU. In one batch (700 sources x 7 wavelengths x 111 px PSFs) the fit takes ~90 GB; with less free memory, or with --memory-limit, the
sources are simulated in batches with the same results (tools/batched_rendering.py). ~4 min per cube in 'predicted' mode, ~12 min in 'fitted'.
Reference (2026-12-16, calibrator installed on 2026-12-01, 'predicted', catalogs of HST_pipeline.py with every star of the field: 665-795
sources per cube), mean |peak error| / FWHM error: 2.9 / 3.6 % on DATACUBEFINALexpcombine_20200224T050448_7388e773, .303 4.8 / 5.3,
.337 9.6 / 11.6, .345 10.7 / 13.6, .871 11.2 / 4.1 % (mean 7.9 / 7.6 %). The other three cubes say less about the calibrator: .821 16.6 / 20.2,
fb6f4016 (NGC 0104) 8.6 / 8.0, d33feab3 (NGC 6441) 9.5 / 3.6 %.
The numbers depend on the catalog as much as on the calibrator: a re-aligned catalog (positions < 1 mas apart) moved .345 by 1 point, and
8 mas moved fb6f4016 from 10.9 / 15.6 %. The catalogs before 2026-12-16, with a third to a half of the stars missing, gave stacked
errors within 2 points of these on the five cubes above (lower or higher) and higher per-source errors on five of the eight.
A retrained calibrator of the same config moves the five-cube mean by ~1 point (6.2-8.2 % over four trainings).

The background matters as much as the PSF here: the field is crowded and the pedestal is 5-15 % of the stacked peak. It is estimated in two
passes (fluxes + background solved together, then the median of what is left between the sources added to it), and removed from the data
before the comparison, since the simulated field carries none. A background 5-10 counts off moves the stacked peak error at 485 nm by 20-30 %.
"""
import sys
import json
import time
import argparse
import warnings
import functools
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
import pandas as pd

from tiptorch._config import project_settings, default_device
from tiptorch.tools.utils import FitMoffat2D_astropy
from tools.observations import MUSEObservation
from tools.multisources import extract_ROIs
from datasets.MUSE_STD_dataset.STD_dataset_utils import MatchRawWithCubes
from datasets.NFM_globular_clusters.HST_catalog import load_sources

print = functools.partial(print, flush=True)

DATA_DIR = Path(project_settings["MUSE_data_folder"]) / "omega_cluster"

# Background priors of the cubes whose background the first pass cannot solve freely (as in development/MUSE_omega_cen.py)
BG_PRIORS = {
    "ADP.2021-05-19T05-26-01.303": [-6.7931, -5.4455, -4.1980, -3.6123, -2.8540, -2.2158, -1.5991],
    "ADP.2021-05-19T05-26-01.345": [-8, -7, -5, -4.5, -4, -3.5, -5],
    "ADP.2021-05-19T05-26-01.337": (np.array([-8, -6, -4, -3.5, -3.5, -3, -5]) + np.array([2.3296, 1.8386, 1.1218, 1.0374, 1.3269, 1.2559, 3.5082]) * 0.9).tolist(),
    "DATACUBEFINALscipost_20220531T034028_d33feab3": [90, 120, 130, 130, 140, 130, 110],
    "DATACUBEFINALscipost_20191102T010934_fb6f4016": [100, 90, 70, 60, 57, 47, 37],
}


def available_cubes() -> list:
    """ Cubes with an HST source table, a reduced cube and a matched raw file """
    matches, _ = MatchRawWithCubes(DATA_DIR / "raw_data", DATA_DIR / "reduced_cubes", verbose=False)
    stems = sorted(p.stem.replace('HST_srcs_', '') for p in (DATA_DIR / "metadata").glob('HST_srcs_*.csv'))
    return [s + '.fits' for s in stems if (s + '.fits') in set(matches['cube'])]


def load_observation(cube: str, device, memory_limit=None) -> MUSEObservation:
    matches, _ = MatchRawWithCubes(DATA_DIR / "raw_data", DATA_DIR / "reduced_cubes", verbose=False)
    cube_path  = DATA_DIR / "reduced_cubes" / cube
    raw_file   = DATA_DIR / "raw_data" / matches.loc[matches['cube'] == cube]['raw'].values[0]
    ob = MUSEObservation(raw_file, cube_path, DATA_DIR / "cached_cubes" / f"{cube_path.stem}.pickle", PSF_size=111, model_type='TipTorch', device=device,
                         memory_limit=memory_limit)

    if cube_path.stem in BG_PRIORS:
        ob.bg_prior = torch.tensor(BG_PRIORS[cube_path.stem], device=ob.device, dtype=ob.cube_sparse.dtype)

    # Every star of the HST table on the valid field (datasets/NFM_globular_clusters/HST_catalog.py)
    sources = load_sources(DATA_DIR / f"metadata/HST_srcs_{cube_path.stem}.csv", ob.field_center, ob.valid_mask)
    ob.sources_table = sources
    return ob


def solve_fluxes_and_background(ob: MUSEObservation, bg_radius: int = 22, max_passes: int = 4, tol: float = 0.5):
    """
    Source fluxes and background, as development/MUSE_omega_cen.py does it: the fluxes are solved with the background (free, or fixed to
    ob.bg_prior), the median of what is left between the sources is added to the background, and the fluxes are solved again. One correction
    leaves < 0.5 counts on most cubes; it is repeated (up to max_passes) while more than `tol` counts are left.
    Returns (model field without background [N_wvl, H, W], data without background, background left between the sources [N_wvl]).
    """
    bg_cube  = lambda: ob.background_sparse.view(ob.N_wvl, 1, 1)
    leftover = lambda field: ob.ExtractBackgroundFromResidue((ob.cube_sparse - field - bg_cube()) * ob.valid_mask, min_radius=2,
                                                             max_radius=bg_radius, border_margin=30, regime='median').squeeze()
    field = ob.SimulateField(full_spectrum=False, disentangle_spectra=True, force_cpu=False)
    left  = leftover(field)
    for _ in range(max_passes):
        ob.bg_prior = ob.background_sparse + left
        ob.background_sparse *= 0.0
        field = ob.SimulateField(full_spectrum=False, disentangle_spectra=True, force_cpu=False)
        left  = leftover(field)
        if left.abs().max() < tol:
            break
    return field, ob.cube_sparse - bg_cube(), left


def stack_metrics(ob: MUSEObservation, data: torch.Tensor, model: torch.Tensor, box: int = 7) -> dict:
    """
    Peak and FWHM errors of the model against the data, from box x box cut-outs around the sources of the PSF fit (weight > 0: in the
    valid field), signed: model - data, in %
    """
    table = ob.sources.table[ob.sources.table['weight'].to_numpy(float) > 0]
    ROIs_D, _, _, ids_D = extract_ROIs(data,  table, box_size=box)
    ROIs_M, _, _, ids_M = extract_ROIs(model, table, box_size=box)
    ids, rows_D, rows_M = np.intersect1d(ids_D, ids_M, return_indices=True)
    D, M = torch.stack(ROIs_D)[rows_D], torch.stack(ROIs_M)[rows_M]   # [N_src, N_wvl, box, box]

    # White-light stack over the sources, per wavelength
    stack_D, stack_M = D.nanmean(dim=0).cpu().numpy(), M.nanmean(dim=0).cpu().numpy()
    peak = (np.nanmax(stack_M, axis=(-2, -1)).astype(float) / np.nanmax(stack_D, axis=(-2, -1)).astype(float) - 1.0) * 100.0

    def fwhm(img):
        fx, fy, _, _ = FitMoffat2D_astropy(img)
        return np.hypot(fx, fy)

    FWHM = np.array([fwhm(m) / fwhm(d) - 1.0 for d, m in zip(stack_D, stack_M)]) * 100.0

    # Spectrally averaged cut-out of every source
    peak_D  = np.nanmax(D.nanmean(dim=1).cpu().numpy(), axis=(-2, -1))
    peak_M  = np.nanmax(M.nanmean(dim=1).cpu().numpy(), axis=(-2, -1))
    per_src = np.abs(peak_M - peak_D) / (np.abs(peak_D) + 1e-10) * 100.0
    flux    = np.clip(table['peak_value'].to_numpy(float)[ids], 0.0, None)

    return {
        'peak_err_mean_abs':          float(np.abs(peak).mean()),
        'FWHM_err_mean_abs':          float(np.abs(FWHM).mean()),
        'peak_err_per_wvl':           np.round(peak, 2).tolist(),
        'FWHM_err_per_wvl':           np.round(FWHM, 2).tolist(),
        'src_peak_err_median':        float(np.median(per_src)),
        'src_peak_err_flux_weighted': float(np.average(per_src, weights=flux)),
    }


def evaluate_cube(cube: str, bundle=None, mode: str = 'predicted', device=default_device, memory_limit=None) -> dict:
    ob = load_observation(cube, device, memory_limit)
    t0 = time.time()
    on_GPU = torch.device(device).type == 'cuda'
    if on_GPU:
        torch.cuda.reset_peak_memory_stats(device)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ob.InitSimulation(path_to_calibrator=bundle)

    predicted = {k: np.round(ob.PSF_model.inputs_manager[k].detach().cpu().numpy().astype(float), 4).tolist()
                 for k in ob.PSF_model.get_param_names() if k not in ('dx_ctrl', 'dy_ctrl', 'F_norm', 'src_dirs_x', 'src_dirs_y')}

    if mode == 'fitted':
        ob.FitPSFModel(repeat=3, max_iter=200, loss_weights={'positive': 0.2, 'log': 5e5}) # the weights of a crowded field, see FitPSFModel
    else:
        ob.FitPSFModel(fit=['astrometry'], repeat=1, max_iter=200)

    model, data, bg_left = solve_fluxes_and_background(ob)
    to_list = lambda t: np.round(t.detach().cpu().numpy().astype(float), 2).tolist()
    result  = {
        'cube': Path(cube).stem, 'mode': mode, 'bundle': str(ob.calibrator.checkpoint_path), 'N_src': int(ob.N_src),
        'wavelengths_nm': np.round(np.asarray(ob.λ_sparse).ravel(), 1).tolist(),
        **stack_metrics(ob, data, model),
        'background': to_list(ob.background_sparse), 'background_left': to_list(bg_left),
        'predicted_params': predicted, 'time_s': round(time.time() - t0, 1),
        'peak_GPU_GB': round(torch.cuda.max_memory_allocated(device) / 1024**3, 2) if on_GPU else None,
    }
    ob.cleanup()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ω Cen check of the NFM calibrator")
    parser.add_argument('--cubes',  nargs='+', default=['DATACUBEFINALexpcombine_20200224T050448_7388e773.fits'], help="cube file names, or 'all'")
    parser.add_argument('--bundle', default=None, help='calibrator bundle (default: the installed NFM_calibrator_bundle.pth)')
    parser.add_argument('--mode',   default='predicted', choices=['predicted', 'fitted'])
    parser.add_argument('--device', default=None)
    parser.add_argument('--out',    default=None, help='JSON file for the results')
    parser.add_argument('--memory-limit', type=float, default=None, help='[GB] cap on the GPU memory of the run (MUSEObservation(memory_limit=...)); default: what is free')
    parser.add_argument('--max-peak-err', type=float, default=None, help='[%%] pass threshold on the mean |peak error| of every cube')
    args = parser.parse_args()

    device  = torch.device(args.device) if args.device else default_device
    cubes   = available_cubes() if args.cubes == ['all'] else args.cubes
    results = []

    for cube in cubes:
        r = evaluate_cube(cube, bundle=args.bundle, mode=args.mode, device=device, memory_limit=args.memory_limit)
        results.append(r)
        print(f"{r['cube'][-28:]:>28s} | peak {r['peak_err_mean_abs']:5.2f} % | FWHM {r['FWHM_err_mean_abs']:5.2f} % | per wavelength (peak) "
              f"{r['peak_err_per_wvl']} | sources: median {r['src_peak_err_median']:.1f} %, flux-weighted {r['src_peak_err_flux_weighted']:.1f} % | "
              f"{r['time_s']:.0f} s" + (f", peak GPU memory {r['peak_GPU_GB']:.1f} GB" if r['peak_GPU_GB'] is not None else ''))
        if args.out:
            with open(args.out, 'w') as f:
                json.dump(results, f, indent=1)

    peaks = np.array([r['peak_err_mean_abs'] for r in results])
    print(f"\n{len(results)} cube(s): mean |peak error| median {np.median(peaks):.2f} %, mean {peaks.mean():.2f} %, worst {peaks.max():.2f} %")

    if args.max_peak_err is not None:
        ok = bool((peaks <= args.max_peak_err).all())
        print(f"[{'PASS' if ok else 'FAIL'}] mean |peak error| <= {args.max_peak_err} % on every cube")
        sys.exit(0 if ok else 1)
