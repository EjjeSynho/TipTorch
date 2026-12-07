"""
SaveState / LoadState of MUSEObservation: a state restored in a new session reproduces the results of the one that saved it, on the
lensed quasar J0957-2242 (the four images A-D, fitted, plus a source simulated only).

Checked:
  - the default location: next to the OB cache, <cache name>_state.pth, announced when the OB is loaded again;
  - the settings of the state (λ_stride, max_nan_fraction, an edited display) replace those of the new OB;
  - the catalog, the spectra (sparse and full, disentangled), the backgrounds, the PSF model, its fit history and the calibrator
    prediction come back as saved; the bad voxels, the hot pixels and the QC mask are those of the session that saved them;
  - GetPSFs, the PSF at a field position and Export (spectra, PSFs, sources, model field) give the results of the session that saved
    them, the model field rendered again from the spectra without a new disentangling (within one quantization step of its file);
  - the calibrator is not loaded until needed; the summary (repr) tells where the model fields come from; a new source rebuilds
    the model keeping the fitted PSF;
  - warnings for a changed calibrator bundle and for other bad_voxels settings.

The OB cache is copied to a temporary folder, so that the state is written there and not into the data folder. ~1-2 min, a few GB of
GPU memory.
Run:  python tests/test_MUSE_OB_state.py [--device cuda:1]
"""
import argparse
import contextlib
import io
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tiptorch._config import project_settings
from tools.observations import MUSEObservation

DATA = Path(project_settings['MUSE_data_folder']) / 'quasars/J0957'

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def max_rel(a, b) -> float:
    a, b = torch.as_tensor(np.asarray(a, dtype=np.float64)), torch.as_tensor(np.asarray(b, dtype=np.float64))
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def same_tree(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a.detach().cpu(), b.detach().cpu())
    return a == b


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
        return float((np.abs(a.astype(np.float64) - b) - 2 * np.finfo(np.float32).eps * np.abs(b)).max() / step)
    return max_rel(a, b)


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
        products_before = ob.Export(tmp / 'before', spectral='full', residual=False, model=True) # the residual: test_MUSE_OB_export.py

        state_path = ob.SaveState(note='test')
        check('SaveState: next to the cache by default', state_path == cache_path.with_name('J0957_state.pth') and state_path.is_file(),
              f'{state_path.name}, {state_path.stat().st_size / 1e3:.0f} kB')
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
        check('catalog restored (IDs, names, positions, weights)', ob.sources_table.equals(before['catalog']),
              f"{ob.sources_table['name'].tolist()}")
        check('spectra restored (full and sparse, disentangled)',
              ob.GetSpectra(spectral='full').equals(before['spectra_full']) and ob.GetSpectra(spectral='sparse').equals(before['spectra_sp'])
              and all(ob._disentangled.values()))
        check('backgrounds restored', torch.equal(ob.background_sparse.cpu(), before['bg_sparse']) and torch.equal(ob.background_full, before['bg_full']))
        check('PSF model, fit history and calibrator prediction restored',
              same_tree(ob._tree_to(ob.PSF_model.inputs_manager.to_dict(), 'cpu'), before['inputs']) and ob.fit_history == before['fit_history']
              and same_tree(ob.PSF_prediction, before['prediction']) and not same_tree(ob.PSF_prediction, before['inputs']))
        check('bad voxels, hot pixels and QC mask as in the saving session',
              len(ob.bad_voxel_table) == before['bad_voxels'] and (None if ob.hot_pixel_table is None else len(ob.hot_pixel_table)) == before['hot_pixels']
              and torch.equal(ob.mask_full.cpu(), before['mask_full']))
        check('calibrator not loaded until needed', ob.calibrator is None and ob._calibrator_path == before['calibrator'])
        check('the summary tells that the model fields come from the restored spectra',
              repr(ob).count('restored, rendered from the spectra on first use') == 2)

        err_psf = max(max_rel(ob.GetPSFs('A', spectral='sparse').data, before['PSFs_sparse']),
                      max_rel(ob.GetPSFs(at=(60, 260), spectral='sparse').data, before['PSF_at']))
        check('GetPSFs: the PSFs of the saving session', err_psf == 0, f'max |Δ| / max {err_psf:.1e}')

        products_after = ob.Export(tmp / 'after', spectral='full', residual=False, model=True) # renders the full model field from the spectra
        err_sparse = max_rel(ob._simulated(full=False).cpu(), before['sim_sparse']) # as DisplaySimulation() does
        err_full   = max_rel(ob.simulated_full, before['sim_full'])
        check('model fields rendered again from the spectra', err_sparse < 1e-5 and err_full < 1e-5 and torch.equal(ob.background_full, before['bg_full']),
              f'sparse {err_sparse:.1e}, full {err_full:.1e} of the maximum')

        # Identical files, but for the model field rendered again: within one quantization step of the compressed file
        errors = {}
        for kind in products_before:
            arrays_before, arrays_after = fits_arrays(products_before[kind]), fits_arrays(products_after[kind])
            errors.update({f'{kind}/{name}': difference(arrays_after[name][0], *arrays_before[name]) if name in arrays_after else float('inf')
                           for name in arrays_before})
        model_steps = errors.pop('model/MODEL', float('inf'))
        # The quantization makes the two files differ by up to one step where the field rendered again falls on the other side of a step
        # boundary, plus the rendering difference itself: err_full of the maximum (~0.01 step on J0957)
        model_before, model_step = fits_arrays(products_before['model'])['MODEL']
        model_bound = 1 + err_full * float(np.nanmax(np.abs(model_before))) / model_step
        worst = max(errors, key=errors.get)
        check('Export: the products of the saving session', set(products_after) == {'spectra', 'psfs', 'sources', 'model'} and
              model_steps <= model_bound and all(e == 0 for e in errors.values()),
              f'model field within {model_steps:.2f} QSTEP (bound {model_bound:.2f}); other extensions: worst {worst} {errors[worst]:.1e}')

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
        ob.cleanup()

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
