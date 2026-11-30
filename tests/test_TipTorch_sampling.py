"""
Sampling of TipTorch along the wavelength: the simulation grid, the detector resampling and the air refractivity, on the MUSE NFM LTAO
configuration (parameter_files/muse_ltao.ini, analytic VLT pupil).

1. Grid: the AO-corrected area (nOtf_AO) and the PSD step dk do not depend on the set of wavelengths (they used to flip between 79 and
   81 px, i.e. 5 % of the PSD normalization, with the float32 rounding of the sampling), and the sampling is exactly 2 (Nyquist).
2. Grid range: the grid is built for a wavelength range (the config wavelengths, or grid_wavelengths) and kept by SetWavelengths for
   wavelengths within it, extended for wavelengths outside of it; a wavelength gives the same PSF in any subset of the wavelengths.
3. Exact resampling (OTF2PSF): equal to the FFT of the grid, flux included, when the detector pixel centres fall on grid pixels (an
   integer sampling factor), centred on (N_pix - 1) / 2 for odd and even N_pix, the legacy centre crop when the detector samples at
   Nyquist or finer (nothing to resample; its centring is the one TIPTOP's TipTorch backend expects), and differentiable. The static OTF
   (pupil autocorrelation) has its zero lag on the central pixel of the odd OTF grid (the legacy resize left it 0.2-0.6 px off).
4. Smoothness along the wavelength: no step or kink between neighbouring wavelengths with the 'exact' resampling (the 'legacy' crop to
   an odd number of grid pixels makes them, which this check must detect), and a refractivity difference between two wavelengths as
   precise as in double precision (n = 1 + N in float32 rounded N to 1.2e-7, ~6 % of the difference).

GPU of the project config (or --device), ~1 min, a few GB. Run:  python tests/test_TipTorch_sampling.py [--device cuda:0]
"""
import argparse
import sys

import numpy as np
import torch

from tiptorch._config import DATA_FOLDER, default_device
from tiptorch.managers.config_manager import ConfigManager
from tiptorch.PSF_models.TipTorch import TipTorch
from tiptorch.tools.air_refraction import AirRefractiveIndexCalculator
from tiptorch.tools.utils import PupilVLT

λ_MIN, λ_MAX = 475e-9, 935e-9 # [m], MUSE NFM

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def make_model(wavelengths, device, fov=64, pixel_scale=None, **kwargs):
    config = ConfigManager().Load(DATA_FOLDER / 'parameter_files' / 'muse_ltao.ini')
    config = ConfigManager().Convert(config, framework='pytorch', device=device, dtype=torch.float32)
    config['sources_science']['Wavelength'] = torch.tensor(np.asarray(wavelengths, dtype=np.float64), device=device, dtype=torch.float32).view(1, -1)
    config['sensor_science']['FieldOfView'] = int(fov)
    if pixel_scale is not None:
        config['sensor_science']['PixelScale'] = torch.tensor(pixel_scale, device=device, dtype=torch.float32)
    pupil = torch.tensor(PupilVLT(samples=320, rotation_angle=0.0), dtype=torch.float32, device=device)
    return TipTorch(config, AO_type='LTAO', pupil=pupil, device=device, **kwargs)


def rel_L2(a, b):
    ''' Relative L2 difference per image of two stacks [..., N, N] '''
    return ((a - b).flatten(-2).norm(dim=-1) / b.flatten(-2).norm(dim=-1))


def second_differences(PSFs):
    ''' Relative L2 norm of the second difference along the wavelength of a stack [N_λ, N, N] '''
    return ((PSFs[2:] - 2 * PSFs[1:-1] + PSFs[:-2]).flatten(1).norm(dim=1) / PSFs[1:-1].flatten(1).norm(dim=1)).cpu().numpy()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--device', default=str(default_device) if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)

    # ── 1. Grid determinism ────────────────────────────────────────────────────────────────────────────────────────────────
    sets = {
        '5 wavelengths':      np.linspace(λ_MIN, λ_MAX, 5),
        '7 wavelengths':      np.linspace(λ_MIN, λ_MAX, 7),
        '31 wavelengths':     np.linspace(λ_MIN, λ_MAX, 31),
        'STD fits (16)':      np.linspace(485e-9, 928.0625e-9, 16),
        'STD subset [1::3]':  np.linspace(485e-9, 928.0625e-9, 16)[1::3],
        'STD subset [2::3]':  np.linspace(485e-9, 928.0625e-9, 16)[2::3],
    }
    grids = {}
    for name, wavelengths in sets.items():
        model = make_model(wavelengths, device)
        grids[name] = (model.nOtf_AO, float(model.dk), model.sampling_min)
        model.cleanup()
    print('  (nOtf_AO, dk, sampling): ' + ', '.join(f'{k} {v[0]} / {v[1]:.6f} / {v[2]}' for k, v in grids.items()))
    check('the AO-corrected area and dk do not depend on the wavelengths (79 px, P3-like exclusion of the cut-off circle)',
          len(set(grids.values())) == 1 and next(iter(grids.values()))[0] == 79)
    check('the sampling is exactly 2 (Nyquist) for an undersampling detector', all(v[2] == 2.0 for v in grids.values()))

    # ── 2. Grid range ───────────────────────────────────────────────────────────────────────────────────────────────────────
    λ_7 = np.linspace(λ_MIN, λ_MAX, 7)
    model = make_model(λ_7, device)
    PSF_all = model().clone() # [1, 7, N, N]
    nOtf_full = model.nOtf
    worst = 0.0
    for subset in ([2, 3, 4], [1, 3, 5], [6], [5, 6]):
        model.SetWavelengths(torch.tensor(λ_7[subset], device=device, dtype=torch.float32))
        worst = max(worst, rel_L2(model(), PSF_all[:, subset]).max().item())
        check(f'wavelengths {subset}: the grid of the whole range is kept', model.nOtf == nOtf_full and model.nOtf_AO == 79)
    check('a wavelength gives the same PSF in any subset of the wavelengths', worst < 1e-5, f'max relative L2 difference {worst:.1e}')

    model.SetWavelengths(torch.tensor([400e-9, 600e-9], device=device, dtype=torch.float32))
    check('wavelengths outside the range extend it (the grid grows)', model.grid_wvl_range[0] < λ_MIN * 0.9 and model.nOtf > nOtf_full,
          f'range {model.grid_wvl_range[0] * 1e9:.0f}-{model.grid_wvl_range[1] * 1e9:.0f} nm, nOtf {nOtf_full} -> {model.nOtf}')
    model.cleanup()

    red = make_model([800e-9, 900e-9], device, grid_wavelengths=(λ_MIN, λ_MAX))
    blue_grid = make_model([λ_MIN, 800e-9, 900e-9], device)
    PSF_red, PSF_blue_grid = red(), blue_grid()[:, 1:]
    check('grid_wavelengths: red wavelengths on the grid of the whole range, as in a model built with the blue end',
          red.nOtf == blue_grid.nOtf and rel_L2(PSF_red, PSF_blue_grid).max().item() < 1e-5,
          f'nOtf {red.nOtf} / {blue_grid.nOtf}, max relative L2 difference {rel_L2(PSF_red, PSF_blue_grid).max().item():.1e}')
    red.cleanup(); blue_grid.cleanup()

    # ── 3. Exact resampling ───────────────────────────────────────────────────────────────────────────────────────────────────
    # A pixel scale that makes the sampling factor exactly 3 at 700 nm: the detector pixel centres fall on every third grid pixel
    λ_0, factor, N_pix = 700e-9, 3, 63
    rad2mas = 3600 * 180 * 1000 / np.pi
    model = make_model([λ_0], device, fov=N_pix, pixel_scale=factor * λ_0 * rad2mas / (2 * 8.0))
    model()
    sf = model.sampling_factor.item()
    OTF = model.OTF
    PSF_big = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(OTF, dim=(-2, -1))), dim=(-2, -1)).abs()
    centre = model.nOtf // 2
    ids = centre + factor * (torch.arange(N_pix, device=device) - (N_pix - 1) // 2)
    reference = PSF_big[..., ids[:, None], ids[None, :]] * factor**2
    exact = model.OTF2PSF(OTF)
    err = ((exact - reference).abs().max() / reference.max()).item()
    check('exact resampling = the FFT of the grid at the pixel centres (integer sampling factor), flux included',
          abs(sf - factor) < 1e-5 and err < 1e-5, f'sampling factor {sf:.6f}, max difference / peak {err:.1e}')
    model.cleanup()

    # Centring: a centro-symmetric OTF gives a PSF symmetric about the image centre (N_pix - 1) / 2, for odd and even sizes alike
    for N_pix in (63, 64):
        model = make_model([600e-9], device, fov=N_pix)
        n = model.nOtf
        u = (torch.arange(n, device=device, dtype=torch.float32) - n // 2) / n
        OTF_sym = torch.exp(-(u[:, None]**2 + 2 * u[None, :]**2) / 0.02).to(torch.complex64).view(1, 1, n, n)
        PSF = model.OTF2PSF(OTF_sym)[0, 0]
        asym = ((PSF - PSF.flip(-2, -1)).abs().max() / PSF.max()).item()
        peak = divmod(PSF.argmax().item(), N_pix)
        check(f'N_pix = {N_pix}: the PSF of a centred OTF is centred on ({N_pix - 1} / 2, {N_pix - 1} / 2)', asym < 1e-5 and
              (N_pix % 2 == 0 or peak == ((N_pix - 1) // 2,) * 2), f'max asymmetry / peak {asym:.1e}, peak at {peak}')
        model.cleanup()

    # Detector at Nyquist or finer (grid pixels = detector pixels, nOtf <= N_pix): nothing to resample, both resamplings are the centre
    # crop of the FFT with its centring (pixel (N_pix - 1) // 2, which TIPTOP's TipTorch backend relies on for even sizes)
    for N_pix in (64, 65):
        model = make_model([1.65e-6], device, fov=N_pix, pixel_scale=14.0)
        model()
        OTF, nOtf, PSFs = model.OTF, model.nOtf, {}
        for resampling in ('exact', 'legacy'):
            model.resampling = resampling
            PSFs[resampling] = model.OTF2PSF(OTF)[0, 0]
        model.cleanup()
        peak = divmod(PSFs['exact'].argmax().item(), N_pix)
        check(f'N_pix = {N_pix}, detector finer than Nyquist (nOtf {nOtf}): exact = legacy crop, peak on ({(N_pix - 1) // 2}, {(N_pix - 1) // 2})',
              torch.equal(PSFs['exact'], PSFs['legacy']) and nOtf <= N_pix and peak == ((N_pix - 1) // 2,) * 2, f'peak at {peak}')

    # Static OTF (the pupil autocorrelation, NCPAs included): zero lag on the central pixel of the odd OTF grid. The FFT autocorrelation of
    # the even padded pupil has it on pixel M / 2, which the legacy resize took for the centre (M - 1) / 2: 0.2 OTF pixel off at nOtf ~ 260
    for resampling in ('exact', 'legacy'):
        model = make_model([600e-9], device, fov=63, resampling=resampling)
        OTF_abs = model.OTF_static.abs().reshape(-1, model.nOtf, model.nOtf)[0].double()
        idx = torch.arange(model.nOtf, device=device, dtype=torch.float64)
        offset = ((OTF_abs.sum(-1) * idx).sum() / OTF_abs.sum()).item() - model.nOtf // 2, ((OTF_abs.sum(-2) * idx).sum() / OTF_abs.sum()).item() - model.nOtf // 2
        asym = ((OTF_abs - OTF_abs.flip(-2, -1)).abs().max() / OTF_abs.max()).item()
        if resampling == 'exact':
            check('static OTF: zero lag on the central pixel of the odd grid, centro-symmetric', max(map(abs, offset)) < 1e-3 and asym < 1e-5,
                  f'centroid offset ({offset[0]:+.1e}, {offset[1]:+.1e}) px, asymmetry {asym:.1e}')
        else:
            check("'legacy': its static OTF offset is detected (sensitivity of the check above)", min(offset) > 0.1,
                  f'centroid offset ({offset[0]:+.3f}, {offset[1]:+.3f}) px of nOtf = {model.nOtf}')
        model.cleanup()

    # Gradients flow through the exact resampling
    model = make_model(np.linspace(λ_MIN, λ_MAX, 3), device)
    with torch.enable_grad():
        r0 = model.r0.detach().clone().requires_grad_(True)
        dx = torch.zeros(1, 3, device=device, requires_grad=True)
        PSF = model({'r0': r0, 'dx': dx})
        (PSF * torch.linspace(0, 1, PSF.shape[-1], device=device)).sum().backward()
    check('gradients flow through the exact resampling (r0, dx)', torch.isfinite(r0.grad).all() and r0.grad.abs().sum() > 0 and
          torch.isfinite(dx.grad).all() and dx.grad.abs().sum() > 0)
    model.cleanup()

    # ── 4. Smoothness along the wavelength ────────────────────────────────────────────────────────────────────────────────────
    # 240 consecutive MUSE NFM slices (0.125 nm) in the blue: they cross 8 crop sizes of the legacy resampling and several float32 steps
    # of n = 1 + N; one batch, so that the grid is the same for all of them
    λ_slices = λ_MIN + 0.125e-9 * np.arange(240)
    counts = {}
    for resampling in ('exact', 'legacy'):
        model = make_model(λ_slices, device, resampling=resampling, grid_wavelengths=(λ_MIN, λ_MAX))
        d2 = second_differences(model()[0])
        counts[resampling] = (int((d2 > 20 * np.median(d2)).sum()), d2.max() / np.median(d2))
        model.cleanup()
    check("'exact': no step or kink between neighbouring wavelengths", counts['exact'][0] == 0,
          f"max second difference {counts['exact'][1]:.1f} x its median")
    check("'legacy': the steps of its crop sizes are detected (sensitivity of the check above)", counts['legacy'][0] > 0,
          f"{counts['legacy'][0]} second differences above 20 x the median, max {counts['legacy'][1]:.0f} x")

    model = make_model(λ_slices[:4], device)
    calc64 = AirRefractiveIndexCalculator(dtype=torch.float64, device=device)
    diff_64 = (calc64.get_refractivity(torch.tensor(λ_slices[:4], device=device, dtype=torch.float64)) -
               calc64.get_refractivity(torch.as_tensor(model.GS_wvl, device=device, dtype=torch.float64))).flatten()
    diff_32 = (model.refr_src_wvl - model.refr_GS_wvl).flatten().double()
    diff_n  = (model.IOR_src_wvl - model.IOR_GS_wvl).flatten().double()
    err_N, err_n = ((diff_32 - diff_64).abs() / diff_64.abs()).max().item(), ((diff_n - diff_64).abs() / diff_64.abs()).max().item()
    check('refractivity differences (dispersion PSDs) as precise as in double precision', err_N < 1e-4,
          f'relative error {err_N:.1e}, from n = 1 + N in float32: {err_n:.1e}')
    model.cleanup()

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
