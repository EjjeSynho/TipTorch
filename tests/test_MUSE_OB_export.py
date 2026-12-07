"""
Export of MUSEObservation: the per-source cubes, the residual and their compression, on the lensed quasar J0957-2242 (the four images
A-D, fitted).

Checked:
  - the files: spectra, PSFs, sources and residual by default, with their compression ratios;
  - SRC_<ID> (the source as the model puts it in the field) = GetPSFs(normalize='flux') within half the quantization step QSTEP, under
    2 % of the noise of every voxel; PSF_<ID> = GetPSFs(normalize='sum') within 1e-6 of its peak;
  - the place of the stamps in the field: STAMPX0 / STAMPY0 / LTV of GetPSFs, and a WCS that gives every stamp voxel the sky position
    and wavelength of its cube voxel;
  - the decomposition: the sum of the sources placed in the field is the model field, and data = sources + BACKGROUND + RESIDUAL to the
    quantization; RESIDUAL is NaN outside the valid field and at the bad voxels, and only there;
  - compress=False writes the exact cubes; spectral='sparse' writes the wavelengths in WAVE.

The OB cache is copied to a temporary folder. ~2 min, a few GB of GPU memory, ~4 GB of RAM.
Run:  python tests/test_MUSE_OB_export.py [--device cuda:1]
"""
import argparse
import contextlib
import io
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tiptorch._config import project_settings
from tools.observations import MUSEObservation

DATA = Path(project_settings['MUSE_data_folder']) / 'quasars/J0957'

FLOAT32_ROUNDING = 2 * np.finfo(np.float32).eps # the rounding of a value restored from its quantized integer, relative

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    device = args.device or project_settings.get('device', 'cuda:0')
    warnings.filterwarnings('ignore', message='.*Card is too long.*')

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        shutil.copy(DATA / 'J0957.pickle', tmp / 'J0957.pickle')
        ob = MUSEObservation(DATA / 'J0957-2242.645.fits.fz', DATA / 'J0957_804.fits', tmp / 'J0957.pickle', device=device)
        ob.DetectSources()
        ob.NameSources(dict(zip(ob.sources_table.index, 'ABCD')))
        with contextlib.redirect_stdout(io.StringIO()): # the iterations of the optimizer
            ob.FitPSFModel(repeat=1, max_iter=30, AO_weight=4, λ_weights={928: 0})
        ob.SimulateField()
        ob.SimulateField(full_spectrum=True)
        ids = ob.sources_table.index.tolist()

        # ── The files ────────────────────────────────────────────────────────────────────────────────────────────────────────────
        start = time.time()
        written = ob.Export(tmp / 'products')
        elapsed = time.time() - start
        N_λ, H, W = ob.cube_full.shape
        with fits.open(written['sources']) as hdul:
            n = hdul[f'SRC_{ids[0]}'].data.shape[-1]
        raw = {'psfs': len(ids) * N_λ * n * n * 4, 'sources': len(ids) * N_λ * n * n * 4, 'residual': N_λ * H * W * 4}
        ratio = {kind: raw[kind] / written[kind].stat().st_size for kind in raw}
        check('Export writes spectra, PSFs, sources and residual, compressed',
              set(written) == {'spectra', 'psfs', 'sources', 'residual'} and ratio['sources'] > 4 and ratio['psfs'] > 2 and ratio['residual'] > 3,
              ', '.join(f"{kind} {written[kind].stat().st_size / 1e6:.0f} MB (x{ratio[kind]:.1f})" for kind in raw) + f', {elapsed:.0f} s')

        # ── The cubes ────────────────────────────────────────────────────────────────────────────────────────────────────────────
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
                # Half a step, plus the float32 rounding of the restored value
                err_src = max(err_src, float((Δ - FLOAT32_ROUNDING * np.abs(cube.data)).max()) / (step / 2))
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

        # ── The decomposition: data = sources + background + residual ───────────────────────────────────────────────────────────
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

        # ── Uncompressed, and the sparse wavelengths ────────────────────────────────────────────────────────────────────────────
        exact = ob.Export(tmp / 'exact', psfs=False, spectra=False, residual=False, compress=False)
        with fits.open(exact['sources']) as hdul:
            same = all(type(hdul[f'SRC_{ID}']) is fits.ImageHDU and np.array_equal(hdul[f'SRC_{ID}'].data, flux[ID].data) for ID in ids)
        check('compress=False: the exact cubes', same)

        sparse = ob.Export(tmp / 'sparse', spectral='sparse')
        with fits.open(sparse['sources']) as s_hdul, fits.open(sparse['residual']) as r_hdul:
            ok = (np.allclose(s_hdul['WAVE'].data['WAVE'], np.ravel(ob.λ_sparse)) and s_hdul[f'SRC_{ids[0]}'].data.shape[0] == ob.N_wvl
                  and r_hdul['RESIDUAL'].data.shape == (ob.N_wvl, H, W) and 'WAVE' in r_hdul)
        check("spectral='sparse': the sparse cubes, wavelengths in WAVE", ok)
        ob.cleanup()

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
