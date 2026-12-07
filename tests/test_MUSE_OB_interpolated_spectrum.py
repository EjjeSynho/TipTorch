"""
λ_stride in MUSEObservation: the full-spectrum products made with interpolated PSFs (one slice in λ_stride simulated, the others
interpolated by PSFModelNFM.SimulateSpectralRangeInterpolated) against the exact ones (every slice simulated), on the quasar J0259-0901
with the sources of examples/MUSE_quasar_example.py (A, B and the extended C, not fitted: the calibrator prediction is enough here).

Checked:
  - the λ_stride setting: default 1, validation, per-call overrides, shown by repr;
  - SimulateField(full_spectrum=True): disentangled spectra, background and model field against the exact run, and the run time;
  - GetPSFs(spectral='full') of the sources and at a field position against the exact PSFs, LSTRIDE in their headers;
  - simulate_range: a sub-range (the bounds off the nodes) is the corresponding part of the full-spectrum PSFs;
  - Export: LSTRIDE in the SPECTRA table (the stride of the disentangling) and in the PSF extensions;
  - SaveState / LoadState: the provenance of the spectra and the λ_stride setting are restored (the one of the new OB is replaced).

Spectra errors are relative to the median |flux| of each source, the background error to the median |background|, the field error to
the field maximum. Results: tests/runs/OB_interpolated_spectrum/results.json. ~2-3 min, a few GB of GPU memory.
Run:  python tests/test_MUSE_OB_interpolated_spectrum.py [--device cuda:0] [--strides 3 9]
"""
import argparse
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tiptorch._config import project_settings
from tools.observations import MUSEObservation

OUTPUT = Path(__file__).resolve().parent / 'runs' / 'OB_interpolated_spectrum'
DATA   = Path(project_settings['MUSE_data_folder']) / 'quasars/J0259'

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(fn, device):
    synchronize(device)
    t0 = time.perf_counter()
    result = fn()
    synchronize(device)
    return time.perf_counter() - t0, result


def rel_L2(approx, exact):
    ''' Per-slice relative L2 difference of two PSF cubes [..., N_λ, N, N], max over everything but the slices '''
    approx, exact = torch.as_tensor(approx), torch.as_tensor(exact)
    return ((approx - exact).flatten(-2).norm(dim=-1) / exact.flatten(-2).norm(dim=-1)).max().item()


def load_ob(device, λ_stride=1):
    ob = MUSEObservation(DATA / 'MUSE.2024-12-05T03_15_37.598.fits.fz', DATA / 'J0259-0901_all.fits', DATA / 'J0259-0901_all.pickle',
                         device=device, λ_stride=λ_stride)
    ob.verbose = False
    return ob


def products(ob):
    ''' The full-spectrum products of the last SimulateField(full_spectrum=True): spectra [N_λ, N_src], background [N_λ], field '''
    spectra = ob.GetSpectra(spectral='full')
    return spectra.to_numpy(), ob.background_full.detach().cpu().numpy().copy(), ob.simulated_full.detach().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--strides', type=int, nargs='+', default=[3, 9])
    args = parser.parse_args()

    device = torch.device(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings('ignore', message='.*not disentangled.*')

    ob = load_ob(device)
    ob.DetectSources(nsigma=35, threshold='auto')
    ob.NameSources({0: 'A', 1: 'B'})
    ob.AddSources([[179, 190]], names='C', fit=False)
    ob._ensure_model()
    ID_A = ob._resolve_ids('A')[0] # GetPSFs keys its dict by ID
    print(f'device {device}, {ob.N_src} sources, cube {tuple(ob.cube_full.shape)}', flush=True)

    # ── The setting ───────────────────────────────────────────────────────────────────────────────────────────────────────────
    rejected = []
    for bad in (0, -3, 2.5, True, '3'):
        try:
            ob.λ_stride = bad
        except (ValueError, TypeError):
            rejected.append(bad)
    check('λ_stride: 1 by default, non-positive / non-integer values rejected', ob.λ_stride == 1 and len(rejected) == 5, f'rejected {rejected}')
    ob.λ_stride = 9
    shown = '1 slice in 9 simulated' in repr(ob)
    ob.λ_stride = 1
    check('repr shows a λ_stride > 1, and only then', shown and 'λ_stride:' not in repr(ob))

    # ── Exact reference ───────────────────────────────────────────────────────────────────────────────────────────────────────
    t_exact, _ = timed(lambda: ob.SimulateField(full_spectrum=True), device)
    spectra_exact, bg_exact, field_exact = products(ob)
    t_PSFs_exact, PSFs_exact = timed(lambda: ob.GetPSFs(spectral='full', normalize=None), device)
    PSF_at_exact = ob.GetPSFs(at=(60, 260), spectral='full', normalize=None).data
    print(f'exact: SimulateField(full) {t_exact:.1f} s, GetPSFs(full) of {ob.N_src} sources {t_PSFs_exact:.1f} s', flush=True)
    check('exact run: no LSTRIDE claim of interpolation (λ_stride = 1)', ob._λ_stride_spectra == 1 and PSFs_exact[ID_A].header['LSTRIDE'] == 1)

    scale_spectra = np.median(np.abs(spectra_exact), axis=0)  # [N_src]
    scale_bg      = np.median(np.abs(bg_exact))
    scale_field   = field_exact.abs().max().item()
    record = {'device': str(device), 'N_src': ob.N_src, 'cube': list(ob.cube_full.shape),
              'exact': {'SimulateField_full_s': t_exact, 'GetPSFs_full_s': t_PSFs_exact}, 'strides': {}}

    for stride in args.strides:
        # The per-call override: the setting of the OB stays 1
        t_interp, _ = timed(lambda: ob.SimulateField(full_spectrum=True, λ_stride=stride), device)
        spectra, bg, field = products(ob)
        err_spectra = (np.abs(spectra - spectra_exact) / scale_spectra).max(axis=0) # per source
        err_bg      = np.abs(bg - bg_exact).max() / scale_bg
        err_field   = (field - field_exact).abs().max().item() / scale_field
        del field

        t_PSFs, PSFs = timed(lambda: ob.GetPSFs(spectral='full', normalize=None, λ_stride=stride), device)
        err_PSFs = max(rel_L2(PSFs[ID].data, PSFs_exact[ID].data) for ID in PSFs)
        PSF_at   = ob.GetPSFs(at=(60, 260), spectral='full', normalize=None, λ_stride=stride)
        err_at   = rel_L2(PSF_at.data, PSF_at_exact)

        r = record['strides'][stride] = {
            'SimulateField_full_s': t_interp, 'speed_up_SimulateField': t_exact / t_interp,
            'GetPSFs_full_s': t_PSFs, 'speed_up_GetPSFs': t_PSFs_exact / t_PSFs,
            'spectra_max_rel_error': dict(zip(map(str, ob.sources_table.index), err_spectra.tolist())),
            'background_max_rel_error': float(err_bg), 'field_max_rel_error': err_field,
            'PSFs_max_rel_L2': err_PSFs, 'PSF_at_max_rel_L2': err_at,
        }
        print(f'λ_stride = {stride}: SimulateField(full) {t_interp:.1f} s ({r["speed_up_SimulateField"]:.1f}x), GetPSFs(full) {t_PSFs:.1f} s '
              f'({r["speed_up_GetPSFs"]:.1f}x)', flush=True)

        check(f'λ_stride = {stride}: setting of the OB unchanged by the per-call override, provenance recorded',
              ob.λ_stride == 1 and ob._λ_stride_spectra == stride and PSFs[ID_A].header['LSTRIDE'] == stride and PSF_at.header['LSTRIDE'] == stride)
        check(f'λ_stride = {stride}: PSFs of the sources and at a field position close to the exact ones', max(err_PSFs, err_at) < 1e-4,
              f'max relative L2 per slice: sources {err_PSFs:.1e}, at (60, 260) {err_at:.1e}')
        check(f'λ_stride = {stride}: disentangled spectra close to the exact ones', err_spectra.max() < 1e-3,
              'max |Δ| / median |flux|: ' + ', '.join(f'{ob._label(ID)} {e:.1e}' for ID, e in zip(ob.sources_table.index, err_spectra)))
        check(f'λ_stride = {stride}: background and model field close to the exact ones', max(err_bg, err_field) < 1e-3,
              f'background max |Δ| / median |bg| {err_bg:.1e}, field max |Δ| / max {err_field:.1e}')

        # A sub-range off the nodes is the corresponding part of the full-spectrum PSFs
        λ_full = ob.PSF_model.λ_full
        a, b = 1000, 1104
        _, PSFs_range, _, λ_range = ob.simulate_range(λ_full[a].item(), λ_full[b].item(), return_PSFs=True, λ_stride=stride)
        positions = ob._positions(list(PSFs.keys()))
        err_range = max(rel_L2(PSFs_range[i], PSFs[ID].data[a:b + 1]) for i, ID in zip(positions, PSFs))
        check(f'λ_stride = {stride}: simulate_range of a sub-range = the slices of the full-spectrum PSFs', len(λ_range) == b + 1 - a and err_range < 1e-6,
              f'slices {a}-{b}, max relative L2 {err_range:.1e}')
        del PSFs, PSFs_range

    # ── Export and state, with the setting of the OB (the last SimulateField used the last stride) ────────────────────────────
    stride = args.strides[-1]
    ob.λ_stride = stride
    with tempfile.TemporaryDirectory() as tmp:
        written = ob.Export(tmp, spectral='full', normalize='sum', model=False)
        with fits.open(written['spectra']) as hdul:
            LSTRIDE_spectra = hdul['SPECTRA'].header.get('LSTRIDE')
        with fits.open(written['psfs']) as hdul:
            LSTRIDE_psfs = {hdu.header.get('LSTRIDE') for hdu in hdul if hdu.name.startswith('PSF_')}
        check('Export: LSTRIDE in SPECTRA and in every PSF extension', LSTRIDE_spectra == stride and LSTRIDE_psfs == {stride},
              f'SPECTRA {LSTRIDE_spectra}, PSFs {LSTRIDE_psfs}')

        state = ob.SaveState(Path(tmp) / 'state.pth')
        ob.cleanup()
        del ob
        torch.cuda.empty_cache()

        ob = load_ob(device, λ_stride=3)
        ob.LoadState(state, device=device)
        check('LoadState: provenance of the spectra and the λ_stride setting restored',
              ob._λ_stride_spectra == stride and ob.λ_stride == stride and f'PSFs: 1 slice in {stride} simulated' in repr(ob))
    print(repr(ob))
    ob.cleanup()

    (OUTPUT / 'results.json').write_text(json.dumps(record, indent=2))
    print(f'\nresults: {OUTPUT / "results.json"}')
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
