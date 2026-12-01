"""
Faint-NGS jitter in MUSEObservation (faint_NGS_jitter=True, the default): for an NGS fainter than the calibrator's training stars at the
same IRLOS frame rate, J_NGS = FAINT_NGS_JITTER_REF * sqrt(10**(0.4 (m - m_floor)) - 1) is added in quadrature to the predicted jitter.

Checked:
  - the law on stub telemetry: zero within the training range (J <= 15.5 at 200 Hz, <= 17.8 at 500 Hz), the values of the three quasars
    it was fitted on, the fallback to the magnitude of the IRLOS images, an unknown magnitude;
  - no change for bright NGS: every omega Cen cube (tests/omega_cen_prediction.py keeps its reference numbers) and nearly all STD stars;
  - J0259 (J = 18.2 at 200 Hz) end to end: the predicted jitter is sqrt(J^2 + 27^2) at every node, the correction is shown by repr and in
    the exported header (NGSMAG, NGSJIT), off with faint_NGS_jitter=False; the fit of the example (SimulateField, FitPSFModel, SimulateField)
    reaches a lower loss and keeps F_ctrl near 1; a rebuild after a source change and SaveState / LoadState keep the jitter and the record.
Results: tests/runs/OB_faint_NGS/results.json. ~2 min, a few GB of GPU memory.
Run:  python tests/test_MUSE_OB_faint_NGS.py [--device cuda:0]
"""
import argparse
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tiptorch._config import project_settings
from tools.observations import MUSEObservation, FAINT_NGS_JITTER_REF

OUTPUT  = Path(__file__).resolve().parent / 'runs' / 'OB_faint_NGS'
QUASARS = Path(project_settings['MUSE_data_folder']) / 'quasars'
OMEGA   = Path(project_settings['MUSE_data_folder']) / 'omega_cluster' / 'cached_cubes'
STD     = Path(project_settings['MUSE_STD_data_folder'])

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def stub(telemetry: dict) -> MUSEObservation:
    ''' An OB with only its reduced telemetry (no data loaded) '''
    ob = MUSEObservation.__new__(MUSEObservation)
    ob.reduced_telemetry = pd.DataFrame({k: [v] for k, v in telemetry.items()})
    return ob


def jitter_of(mag, rate=200, mag_2x2=None) -> float:
    return stub({'NGS mag (from ph.)': mag, 'NGS mag (from 2x2)': mag_2x2, 'frequency': rate})._faint_NGS_jitter()


def cached_telemetry(path: Path) -> dict:
    with open(path, 'rb') as f:
        tel = pickle.load(f)['All data']
    return {c: tel[c].iloc[0] for c in ('NGS mag (from ph.)', 'NGS mag (from 2x2)', 'frequency') if c in tel.columns}


def J_ctrl(ob) -> torch.Tensor:
    return ob.PSF_model.inputs_manager['J_ctrl'].detach().cpu().flatten().clone()


def fit_example(ob) -> dict:
    ''' The fit of examples/MUSE_quasar_example.py; the final loss with the default weights and F_ctrl '''
    ob.SimulateField()
    ob.FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100)
    w = ob._compute_fitting_weights()
    with torch.no_grad():
        loss = float(ob.loss(None, ob.cube_sparse, lambda x: ob.simulate_sparse(x, w.subset)[0], w))
    return {'loss': loss, 'F_ctrl': ob.PSF_model.inputs_manager['F_ctrl'].detach().cpu().flatten().tolist(), 'J_ctrl': J_ctrl(ob).tolist()}


def load_J0259(device, **kwargs) -> MUSEObservation:
    D = QUASARS / 'J0259'
    ob = MUSEObservation(D / 'MUSE.2024-12-05T03_15_37.598.fits.fz', D / 'J0259-0901_all.fits', D / 'J0259-0901_all.pickle', device=device, **kwargs)
    ob.verbose = False
    ob.DetectSources(nsigma=35, threshold='auto')
    ob.NameSources({0: 'A', 1: 'B'})
    ob._ensure_model()
    return ob


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    record = {}

    # ── The law ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
    inside = {'200 Hz, J 12': jitter_of(12.0), '200 Hz, J 15.5': jitter_of(15.5), '500 Hz, J 17.0': jitter_of(17.0, 500),
              '500 Hz, J 17.8': jitter_of(17.8, 500), 'unknown J': jitter_of(np.nan), 'J inf': jitter_of(np.inf)}
    check('zero within the training range and for an unknown magnitude', all(v == 0 for v in inside.values()), str(inside))
    quasars = {'J0957': (17.24, 15.9), 'J0259': (18.23, 27.0), 'J0144': (18.39, 29.1)}
    values = {name: jitter_of(mag) for name, (mag, _) in quasars.items()}
    check('the values of the quasars the law was fitted on (200 Hz)', all(abs(values[n] - q[1]) < 0.1 for n, q in quasars.items()),
          ', '.join(f'{n} J={q[0]}: {values[n]:.1f} mas' for n, q in quasars.items()))
    beyond_500, unknown_rate = jitter_of(18.5, 500), jitter_of(18.23, np.nan)
    check('500 Hz: only beyond J = 17.8; an unknown frame rate uses J = 15.5', 0 < beyond_500 < 10 and abs(unknown_rate - values['J0259']) < 1e-9,
          f'500 Hz J 18.5: {beyond_500:.1f} mas')
    fallback = jitter_of(np.inf, 200, mag_2x2=18.23)
    check('falls back to the magnitude of the IRLOS images', abs(fallback - values['J0259']) < 1e-9)
    record['law'] = {'inside': inside, 'quasars': values, '500 Hz J 18.5': beyond_500}

    # ── The cached quasar OBs give the values above ───────────────────────────────────────────────────────────────────────────
    caches = {'J0957': QUASARS / 'J0957/J0957-2242.804-003.pickle', 'J0259': QUASARS / 'J0259/J0259-0901_all.pickle',
              'J0144': QUASARS / 'J0144/J0144-5745.pickle'}
    from_cache = {n: stub(cached_telemetry(p))._faint_NGS_jitter() for n, p in caches.items() if p.exists()}
    check('the cached quasar OBs give their values', len(from_cache) == 3 and all(abs(from_cache[n] - quasars[n][1]) < 0.1 for n in from_cache),
          ', '.join(f'{n} {v:.1f} mas' for n, v in from_cache.items()))

    # ── Bright NGS: nothing changes ───────────────────────────────────────────────────────────────────────────────────────────
    omega = {p.stem: stub(cached_telemetry(p))._faint_NGS_jitter() for p in sorted(OMEGA.glob('*.pickle'))}
    check('omega Cen: no correction for any cube', len(omega) > 0 and all(v == 0 for v in omega.values()), f'{len(omega)} cubes')
    with open(STD / 'muse_df.pickle', 'rb') as f:
        muse_df = pickle.load(f)
    std = np.array([stub({c: row[c] for c in ('NGS mag (from ph.)', 'NGS mag (from 2x2)', 'frequency')})._faint_NGS_jitter()
                    for _, row in muse_df.iterrows()])
    check('STD training stars: at most 1 % corrected, by at most 5 mas', (std > 0).mean() <= 0.01 and std.max() <= 5,
          f'{(std > 0).sum()} of {len(std)} corrected, max {std.max():.1f} mas')
    record['omega_cen'] = omega
    record['STD_corrected'] = {'N': int((std > 0).sum()), 'of': len(std), 'max_mas': float(std.max())}

    # ── J0259 end to end ──────────────────────────────────────────────────────────────────────────────────────────────────────
    ob_off = load_J0259(device, faint_NGS_jitter=False)
    J_off = J_ctrl(ob_off)
    header_off = ob_off._provenance_header()
    check('faint_NGS_jitter=False: prediction unchanged, nothing recorded',
          ob_off.NGS_jitter == 0 and 'NGS J' not in repr(ob_off) and header_off['NGSJIT'] == 0)
    fit_off = fit_example(ob_off)
    ob_off.cleanup(); del ob_off; torch.cuda.empty_cache()

    ob = load_J0259(device)
    J_on, J_NGS = J_ctrl(ob), ob.NGS_jitter
    header = ob._provenance_header()
    check('J0259: J_ctrl = sqrt(J_predicted^2 + J_NGS^2) at every node', abs(J_NGS - 27.0) < 0.1 and torch.allclose(J_on, torch.sqrt(J_off**2 + J_NGS**2), rtol=1e-5),
          f'predicted {np.round(J_off.numpy(), 1)} -> {np.round(J_on.numpy(), 1)} mas')
    check('J0259: shown by repr and in the exported header', 'NGS J = 18.2' in repr(ob) and f'+{J_NGS:.0f} mas' in repr(ob)
          and abs(header['NGSMAG'] - 18.23) < 0.01 and abs(header['NGSJIT'] - J_NGS) < 0.01, f"NGSMAG {header['NGSMAG']}, NGSJIT {header['NGSJIT']}")

    fit_on = fit_example(ob)
    F = np.array(fit_on['F_ctrl'])
    check('J0259 fit: lower loss than from the uncorrected prediction, F_ctrl near 1', fit_on['loss'] < fit_off['loss'] - 0.005 and np.abs(F - 1).max() < 0.05,
          f"loss {fit_off['loss']:.4f} -> {fit_on['loss']:.4f}, F_ctrl {np.round(fit_off['F_ctrl'], 2)} -> {np.round(F, 2)}")
    record['J0259'] = {'J_off': J_off.tolist(), 'J_on': J_on.tolist(), 'fit_off': fit_off, 'fit_on': fit_on}

    # A rebuild after a source change keeps the fitted jitter and the record
    J_fit = J_ctrl(ob)
    ob.AddSources([[179, 190]], names='C', fit=False)
    ob._ensure_model()
    check('rebuild after a source change: fitted jitter and record kept', torch.allclose(J_ctrl(ob), J_fit) and ob.NGS_jitter == J_NGS)

    with tempfile.TemporaryDirectory() as tmp:
        state = ob.SaveState(Path(tmp) / 'state.pth')
        ob.cleanup(); del ob; torch.cuda.empty_cache()
        D = QUASARS / 'J0259'
        ob = MUSEObservation(D / 'MUSE.2024-12-05T03_15_37.598.fits.fz', D / 'J0259-0901_all.fits', D / 'J0259-0901_all.pickle',
                             device=device, faint_NGS_jitter=False)
        ob.verbose = False
        ob.LoadState(state, device=device)
        check('SaveState / LoadState: jitter and record restored (whatever the setting of the new OB)',
              torch.allclose(J_ctrl(ob), J_fit) and ob.NGS_jitter == J_NGS and 'NGS J = 18.2' in repr(ob))
    ob.cleanup()

    (OUTPUT / 'results.json').write_text(json.dumps(record, indent=2, default=float))
    print(f'\nresults: {OUTPUT / "results.json"}')
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
