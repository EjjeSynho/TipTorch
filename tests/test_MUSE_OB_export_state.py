"""
Export and SaveState / LoadState of MUSEObservation, on the lensed quasar J0957-2242 (the four images A-D, fitted, plus a source
simulated only, λ_stride = 3). One session is exported, saved and restored in a new session, which must reproduce its results.

Checked, Export:
  - the files: spectra, PSFs, sources, residual and model field, with their compression ratios;
  - SRC_<ID> (the source as the model puts it in the field) = GetPSFs(normalize='flux') within half the quantization step QSTEP, under
    2 % of the noise of every voxel; PSF_<ID> = GetPSFs(normalize='sum') within 1e-6 of its peak;
  - the place of the stamps in the field: STAMPX0 / STAMPY0 / LTV of GetPSFs, and a WCS that gives every stamp voxel the sky position
    and wavelength of its cube voxel;
  - the decomposition: the sum of the sources placed in the field is the model field, and data = sources + BACKGROUND + RESIDUAL to the
    quantization; RESIDUAL is NaN outside the valid field and at the bad voxels, and only there;
  - compress=False writes the exact cubes; spectral='sparse' writes the wavelengths in WAVE.
Checked, SaveState / LoadState:
  - the default location: next to the OB cache, <cache name>_state.pth, announced when the OB is loaded again;
  - the settings of the state (λ_stride, max_nan_fraction, an edited display) replace those of the new OB;
  - the state holds parameters only (no spectra, backgrounds or fields) and stays small;
  - the catalog, the PSF model, its fit history and the calibrator prediction come back as saved; the bad voxels, the hot pixels and
    the QC mask are those of the session that saved them;
  - the spectra (sparse and full), the backgrounds and the model fields are disentangled again from the cube by LoadState and match
    those of the saving session; LoadState(recompute=False) restores the parameters only;
  - GetPSFs, the PSF at a field position and Export (spectra, PSFs, sources, model field) give the results of the session that saved
    them (the model field within one quantization step of its file);
  - the calibrator is not loaded until needed; a new source rebuilds the model keeping the fitted PSF;
  - warnings for a changed calibrator bundle and for other bad_voxels settings.

The OB cache is copied to a temporary folder, so that the state is written there and not into the data folder. ~3 min, a few GB of GPU
memory, ~4 GB of RAM.
Run:  python tests/test_MUSE_OB_export_state.py [--device cuda:1]
"""
import argparse
import contextlib
import io
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS

from _common import check, finish
from tiptorch._config import project_settings
from tools.observations import MUSEObservation

DATA = Path(project_settings['MUSE_data_folder']) / 'quasars/J0957'

FLOAT32_ROUNDING = 2 * np.finfo(np.float32).eps # the rounding of a value restored from its quantized integer, relative


def max_rel(a, b) -> float:
    a, b = torch.as_tensor(np.asarray(a, dtype=np.float64)), torch.as_tensor(np.asarray(b, dtype=np.float64))
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def same_tree(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a.detach().cpu(), b.detach().cpu())
    return a == b


def tensors(tree):
    """ Every tensor of a nested dict / list. """
    if torch.is_tensor(tree):
        yield tree
    elif isinstance(tree, dict):
        for value in tree.values():
            yield from tensors(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            yield from tensors(value)


def fits_arrays(path) -> dict:
    """ The data of every extension of a FITS file, {name: (array, quantization step QSTEP or None)}: the images, and the tables column
        by column. """
    arrays = {}
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if isinstance(hdu, fits.BinTableHDU):
                arrays.update({f'{hdu.name}.{column}': (np.asarray(hdu.data[column]), None) for column in hdu.columns.names})
            elif hdu.data is not None:
                arrays[hdu.name] = (np.asarray(hdu.data), hdu.header.get('QSTEP'))
    return arrays


def difference(a, b, step=None) -> float:
    """ max |a - b| in quantization steps when the data are quantized with a fixed step, else / max |b|; 0 / 1 for equal / different
        text. """
    if a.shape != b.shape:
        return float('inf')
    if a.dtype.kind not in 'fiu':
        return float(not np.array_equal(a, b))
    if step: # plus the float32 rounding of the restored values
        return float((np.abs(a.astype(np.float64) - b) - FLOAT32_ROUNDING * np.abs(b)).max() / step)
    return max_rel(a, b)


def check_export(ob, written, elapsed, tmp):
    """ The files written by Export(): their content against the OB, the decomposition of the data, the exact and sparse variants """
    ids = ob.sources_table.index.tolist()
    N_λ, H, W = ob.cube_full.shape
    with fits.open(written['sources']) as hdul:
        n = hdul[f'SRC_{ids[0]}'].data.shape[-1]
    raw = {'psfs': len(ids) * N_λ * n * n * 4, 'sources': len(ids) * N_λ * n * n * 4, 'residual': N_λ * H * W * 4}
    ratio = {kind: raw[kind] / written[kind].stat().st_size for kind in raw}
    check('Export writes spectra, PSFs, sources, residual and model field, compressed',
          set(written) == {'spectra', 'psfs', 'sources', 'residual', 'model'} and ratio['sources'] > 4 and ratio['psfs'] > 2 and ratio['residual'] > 3,
          ', '.join(f"{kind} {written[kind].stat().st_size / 1e6:.0f} MB (x{ratio[kind]:.1f})" for kind in raw) + f', {elapsed:.0f} s')

    # ── The cubes ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    flux = ob.GetPSFs(spectral='full', normalize='flux')
    psfs = ob.GetPSFs(spectral='full', normalize='sum')
    sigma = torch.sqrt(ob.cube_stat.clamp(min=0)).numpy()
    err_src, err_src_sigma, err_psf, placed_ok, steps = 0.0, 0.0, 0.0, True, set()
    cube_wcs = WCS(ob.cube_header)
    with fits.open(written['sources']) as src_hdul, fits.open(written['psfs']) as psf_hdul:
        for ID in ids:
            hdu, cube = src_hdul[f'SRC_{ID}'], flux[ID]
            step = hdu.header['QSTEP']; steps.add(step)
            x0, y0 = cube.origin
            Δ = np.abs(hdu.data - cube.data)
            # SUBTRACTIVE_DITHER_2 uses a tile offset near 2**31 * step. Even a near-zero voxel can lose one
            # float64 spacing at that offset during reconstruction, in addition to rounding the result to float32.
            offset_rounding = np.spacing(2.0**31 * step)
            err_src = max(err_src, (float((Δ - FLOAT32_ROUNDING * np.abs(cube.data)).max()) - offset_rounding) / (step / 2))
            s = sigma[:, y0:y0 + n, x0:x0 + n]
            err_src_sigma = max(err_src_sigma, float(np.max(Δ[s > 0] / s[s > 0])))
            err_psf = max(err_psf, float(np.abs(psf_hdul[f'PSF_{ID}'].data - psfs[ID].data).max() / psfs[ID].data.max()))

            # The place of the stamp: header keywords, and the WCS of every voxel
            h = hdu.header
            placed_ok &= (h['STAMPX0'], h['STAMPY0']) == (x0, y0) and (h['LTV1'], h['LTV2']) == (-x0, -y0) and h['BUNIT'] == ob.flux_unit
            k, j, i = np.meshgrid([0, N_λ // 2, N_λ - 1], [0, n // 2, n - 1], [0, n // 2, n - 1], indexing='ij')
            stamp_world = WCS(h).wcs_pix2world(i.ravel(), j.ravel(), k.ravel(), 0)
            cube_world  = cube_wcs.wcs_pix2world(i.ravel() + x0, j.ravel() + y0, k.ravel(), 0)
            placed_ok &= all(np.allclose(a, b, rtol=0, atol=1e-10) for a, b in zip(stamp_world, cube_world))
    check('SRC_<ID> = GetPSFs(normalize=flux) within QSTEP/2, under 2 % of the noise of every voxel', err_src <= 1 and err_src_sigma < 0.02,
          f'max |Δ| = {err_src:.2f} QSTEP/2, {err_src_sigma:.1e} σ; QSTEP {steps}')
    check('PSF_<ID> = GetPSFs(normalize=sum) within 1e-6 of the peak', err_psf < 1e-6, f'{err_psf:.1e}')
    check('stamps at the place of their source: STAMPX0/Y0, LTV and a WCS matching the cube voxel by voxel', placed_ok)

    # ── The decomposition: data = sources + background + residual ───────────────────────────────────────────────────────────────
    with fits.open(written['sources']) as src_hdul, fits.open(written['residual']) as res_hdul:
        field = np.zeros((N_λ, H, W), dtype=np.float32)
        for ID in ids:
            h, d = src_hdul[f'SRC_{ID}'].header, src_hdul[f'SRC_{ID}'].data
            x0, y0 = h['STAMPX0'], h['STAMPY0']
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + n, W), min(y0 + n, H) # cut at the edges of the cube
            field[:, ya:yb, xa:xb] += d[:, ya - y0:yb - y0, xa - x0:xb - x0]
        background = res_hdul['BACKGROUND'].data
        residual   = res_hdul['RESIDUAL'].data
        res_header = res_hdul['RESIDUAL'].header

    model = ob.simulated_full.numpy()
    err_model = float((np.abs(field - model) - len(ids) * FLOAT32_ROUNDING * np.abs(model)).max()) / (step / 2)
    check('the sources placed in the field add up to the model field', err_model <= len(ids), f'max |Δ| = {err_model:.2f} QSTEP/2')
    del model

    data = ob.cube_full.numpy()
    finite = np.isfinite(residual)
    rebuilt = field + background[:, None, None] + residual
    good = finite & (sigma > 0)
    Δσ = np.abs(rebuilt[good] - data[good]) / sigma[good]
    check('data = sources + BACKGROUND + RESIDUAL, to the quantization', Δσ.max() < 0.5 and np.sqrt(np.mean(Δσ**2)) < 0.1,
          f'|Δ|/σ max {Δσ.max():.2f}, rms {np.sqrt(np.mean(Δσ**2)):.3f}; RESIDUAL QLEVEL {res_header.get("QLEVEL")}')
    del rebuilt, field

    expected_nan = np.zeros_like(finite)
    expected_nan[:, ~ob.valid_mask.squeeze().bool().cpu().numpy()] = True
    bad = ob._bad_voxel_indices().numpy()
    expected_nan[bad[:, 0], bad[:, 1], bad[:, 2]] = True
    check('RESIDUAL is NaN outside the valid field and at the bad voxels, only there', np.array_equal(~finite, expected_nan),
          f'{(~finite).sum()} NaN voxels, {len(bad)} bad voxels')
    del residual, finite, expected_nan

    # ── Uncompressed, and the sparse wavelengths ────────────────────────────────────────────────────────────────────────────────
    exact = ob.Export(tmp / 'exact', psfs=False, spectra=False, residual=False, compress=False)
    with fits.open(exact['sources']) as hdul:
        same = all(type(hdul[f'SRC_{ID}']) is fits.ImageHDU and np.array_equal(hdul[f'SRC_{ID}'].data, flux[ID].data) for ID in ids)
    check('compress=False: the exact cubes', same)

    sparse = ob.Export(tmp / 'sparse', spectral='sparse')
    with fits.open(sparse['sources']) as s_hdul, fits.open(sparse['residual']) as r_hdul:
        ok = (np.allclose(s_hdul['WAVE'].data['WAVE'], np.ravel(ob.λ_sparse)) and s_hdul[f'SRC_{ids[0]}'].data.shape[0] == ob.N_wvl
              and r_hdul['RESIDUAL'].data.shape == (ob.N_wvl, H, W) and 'WAVE' in r_hdul)
    check("spectral='sparse': the sparse cubes, wavelengths in WAVE", ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    device = args.device or project_settings.get('device', 'cuda:0')
    warnings.filterwarnings('ignore', message='.*Card is too long.*')

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        raw_path, cube_path = DATA / 'J0957-2242.645.fits.fz', DATA / 'J0957_804.fits'
        cache_path = tmp / 'cache' / 'J0957.pickle'
        cache_path.parent.mkdir()
        shutil.copy(DATA / 'J0957.pickle', cache_path)

        # ── A session: sources, fit, spectra, export ─────────────────────────────────────────────────────────────────────────────
        ob = MUSEObservation(raw_path, cube_path, cache_path, device=device, λ_stride=3)
        ob.max_nan_fraction = 0.6
        ob.display['scale'] = 'equalize'
        ob.DetectSources()
        ob.NameSources(dict(zip(ob.sources_table.index, 'ABCD')))
        ob.AddSources([[120, 120]], names='field', fit=False)
        with contextlib.redirect_stdout(io.StringIO()): # the iterations of the optimizer
            ob.FitPSFModel(repeat=1, max_iter=30, AO_weight=4, λ_weights={928: 0})
        ob.SimulateField()
        ob.SimulateField(full_spectrum=True)

        start = time.time()
        products_before = ob.Export(tmp / 'before', spectral='full', model=True)
        check_export(ob, products_before, time.time() - start, tmp)

        before = {
            'catalog':      ob.sources_table.copy(),
            'spectra_full': ob.GetSpectra(spectral='full'),
            'spectra_sp':   ob.GetSpectra(spectral='sparse'),
            'bg_sparse':    ob.background_sparse.cpu().clone(),
            'bg_full':      ob.background_full.cpu().clone(),
            'sim_sparse':   ob.simulated_sparse.cpu().clone(),
            'sim_full':     ob.simulated_full.cpu().clone(),
            'inputs':       ob._tree_to(ob.PSF_model.inputs_manager.to_dict(), 'cpu'),
            'prediction':   ob._tree_to(ob.PSF_prediction, 'cpu'),
            'fit_history':  list(ob.fit_history),
            'mask_full':    ob.mask_full.cpu().clone(),
            'bad_voxels':   len(ob.bad_voxel_table),
            'hot_pixels':   None if ob.hot_pixel_table is None else len(ob.hot_pixel_table),
            'PSFs_sparse':  ob.GetPSFs('A', spectral='sparse').data,
            'PSF_at':       ob.GetPSFs(at=(60, 260), spectral='sparse').data,
            'calibrator':   ob._calibrator_path,
        }

        floor = ob.background_floor.cpu().clone() # the original automatic floor survives both solves
        state_path = ob.SaveState(note='test')
        check('SaveState: next to the cache by default', state_path == cache_path.with_name('J0957_state.pth') and state_path.is_file(),
              f'{state_path.name}, {state_path.stat().st_size / 1e3:.0f} kB')
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        largest = max((t.numel() for t in tensors(saved)), default=0)
        check('the state holds parameters only: no spectra, backgrounds or fields',
              not any('spectra_' in key for key in saved['sources']) and not any('background' in key for key in saved['spectra'])
              and largest < ob.N_wvl_full and state_path.stat().st_size < 100e3,
              f'{state_path.stat().st_size / 1e3:.0f} kB, largest tensor {largest} values, {ob.N_wvl_full} spectral slices')
        ob.cleanup(); del ob; torch.cuda.empty_cache()

        # ── A new session ────────────────────────────────────────────────────────────────────────────────────────────────────────
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ob = MUSEObservation(raw_path, cube_path, cache_path, device=device) # λ_stride = 1, default settings
        check('a new OB announces the saved state', 'ob.LoadState() restores it' in out.getvalue())

        ob.LoadState()
        check('settings restored (λ_stride, max_nan_fraction, edited display)',
              ob.λ_stride == 3 and ob.max_nan_fraction == 0.6 and ob.display['scale'] == 'equalize',
              f'λ_stride {ob.λ_stride}, max_nan_fraction {ob.max_nan_fraction}, scale {ob.display["scale"]}')
        check('background settings restored (method, floor of the fit)',
              ob.background_method == 'median' and ob.background_floor is not None and torch.equal(ob.background_floor.cpu(), floor),
              f'{ob.background_method}, floor {[round(v, 3) for v in floor.tolist()]}')
        check('catalog restored (IDs, names, positions, weights)', ob.sources_table.equals(before['catalog']),
              f"{ob.sources_table['name'].tolist()}")
        # Disentangled again from the cube: the same values on the same machine, the tolerance is for the float rounding of another one
        err_spectra = max(max_rel(ob.GetSpectra(spectral='full').to_numpy(), before['spectra_full'].to_numpy()),
                          max_rel(ob.GetSpectra(spectral='sparse').to_numpy(), before['spectra_sp'].to_numpy()))
        check('spectra disentangled again (full and sparse), with the λ_stride of the saving session',
              err_spectra < 1e-5 and all(ob._disentangled.values()) and ob._λ_stride_spectra == 3 and
              ob.GetSpectra(spectral='full').attrs['disentangled'], f'max |Δ| / max {err_spectra:.1e}')
        err_bg = max(max_rel(ob.background_sparse.cpu(), before['bg_sparse']), max_rel(ob.background_full, before['bg_full']))
        check('backgrounds solved again', err_bg < 1e-5, f'max |Δ| / max {err_bg:.1e}')
        check('PSF model, fit history and calibrator prediction restored',
              same_tree(ob._tree_to(ob.PSF_model.inputs_manager.to_dict(), 'cpu'), before['inputs']) and ob.fit_history == before['fit_history']
              and same_tree(ob.PSF_prediction, before['prediction']) and not same_tree(ob.PSF_prediction, before['inputs']))
        check('bad voxels, hot pixels and QC mask as in the saving session',
              len(ob.bad_voxel_table) == before['bad_voxels'] and (None if ob.hot_pixel_table is None else len(ob.hot_pixel_table)) == before['hot_pixels']
              and torch.equal(ob.mask_full.cpu(), before['mask_full']))
        check('calibrator not loaded until needed', ob.calibrator is None and ob._calibrator_path == before['calibrator'])
        check('the model fields are simulated by LoadState', ob.simulated_sparse is not None and ob.simulated_full is not None)

        err_psf = max(max_rel(ob.GetPSFs('A', spectral='sparse').data, before['PSFs_sparse']),
                      max_rel(ob.GetPSFs(at=(60, 260), spectral='sparse').data, before['PSF_at']))
        check('GetPSFs: the PSFs of the saving session', err_psf == 0, f'max |Δ| / max {err_psf:.1e}')

        products_after = ob.Export(tmp / 'after', spectral='full', residual=False, model=True)
        err_sparse = max_rel(ob._simulated(full=False).cpu(), before['sim_sparse']) # as DisplaySimulation() does
        err_full   = max_rel(ob.simulated_full, before['sim_full'])
        check('model fields of the saving session', err_sparse < 1e-5 and err_full < 1e-5, f'sparse {err_sparse:.1e}, full {err_full:.1e} of the maximum')

        # The same files (the residual is checked above). The tolerances are for the float rounding of another machine: one step for the
        # extensions quantized with a fixed step (QSTEP: the source cubes and the model field), 1e-5 of the maximum for the others
        errors, limits = {}, {}
        for kind in products_after:
            arrays_before, arrays_after = fits_arrays(products_before[kind]), fits_arrays(products_after[kind])
            for name, (array, step) in arrays_before.items():
                errors[f'{kind}/{name}'] = difference(arrays_after[name][0], array, step) if name in arrays_after else float('inf')
                limits[f'{kind}/{name}'] = 1 if step else 1e-5
        worst = max(errors, key=lambda name: errors[name] / limits[name])
        check('Export: the products of the saving session', set(products_after) == {'spectra', 'psfs', 'sources', 'model'} and
              all(errors[name] <= limits[name] for name in errors),
              f"model field within {errors.get('model/MODEL', float('inf')):.2f} QSTEP; worst extension: {worst} {errors[worst]:.1e} "
              f"(limit {limits[worst]:g})")

        # A new source: the model is rebuilt with the calibrator of the state, keeping the fitted PSF
        J_fit = ob.PSF_model.inputs_manager['J_ctrl'].detach().clone()
        ob.AddSources([[100, 240]], fit=False)
        with contextlib.redirect_stdout(io.StringIO()):
            ob._ensure_model()
        check('a new source after LoadState: model rebuilt, fitted PSF kept', ob.N_src == 6 and torch.equal(ob.PSF_model.inputs_manager['J_ctrl'], J_fit)
              and ob.calibrator is not None and len(ob.fit_history) == 1)

        # Warnings: a changed calibrator bundle, other bad_voxels settings
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        state['model']['calibrator']['sha256'] = '0' * 64
        torch.save(state, tmp / 'changed.pth')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ob.LoadState(tmp / 'changed.pth')
        check('warning: calibrator bundle changed since the state was saved', any('has changed since this state was saved' in str(w.message) for w in caught))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ob._apply_settings({**state['settings'], 'bad_voxels': None})
        check('warning: other bad_voxels settings', any('bad_voxels=False' in str(w.message) for w in caught))

        # The parameters only: the spectra are left to SimulateField()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ob.LoadState(recompute=False)
        check('LoadState(recompute=False): the PSF model without the spectra', ob.PSF_model is not None and not any(ob._disentangled.values())
              and ob.simulated_sparse is None and ob.simulated_full is None and ob.sources.spectra_full_true is None
              and 'SimulateField(), SimulateField(full_spectrum=True)' in out.getvalue())
        check('LoadState(recompute=False) returns to the saved floor until the next solve',
              torch.equal(ob.GetBackground().flatten().cpu(), floor))
        ob.cleanup()

    finish()


if __name__ == '__main__':
    main()
