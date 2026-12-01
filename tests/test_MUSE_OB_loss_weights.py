"""
FitPSFModel(loss_weights=...): re-weighting the terms of the fit loss, on the quasar J0259-0901 with the sources A and B of
examples/MUSE_quasar_example.py, as there: SimulateField(), FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2,
max_iter=100), SimulateField() (the fit starts from the spectra disentangled by the first SimulateField). Without the faint-NGS jitter
(faint_NGS_jitter=False): with it, the 5-8 px ring of A varies by +-8 % from run to run at equal loss, too much to compare weightings.

Checked:
  - validation: unknown terms, negative / non-finite / boolean weights and non-dict values rejected, before any fit;
  - _compute_fitting_weights: the given terms replaced, the others at their defaults;
  - the fit with {'positive': 1.0, 'MSE': 1800} against the default one, each on a fresh OB: the 5-8 px ring of A closer to the data
    (by 1.5-6 points over 7-8 % under, varying from run to run),
    the peaks of A and B within 1.5 % of the default fit (they move by 0.3-1 %, varying from run to run), the 8-16 px rings not worse than
    the run-to-run scatter (their worst ring varies by ~0.02 between identical runs);
  - provenance: fit_history, repr and the FITLOSS card of the exported headers, none of them for the default weights.

Ratios are model / (data - background) summed over annuli around a source (the other sources masked within 12 px) and over the sparse
wavelengths, after SimulateField(). Results: tests/runs/OB_loss_weights/results.json. ~1-2 min, a few GB of GPU memory.
Run:  python tests/test_MUSE_OB_loss_weights.py [--device cuda:0]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tiptorch._config import project_settings
from tools.observations import MUSEObservation

OUTPUT = Path(__file__).resolve().parent / 'runs' / 'OB_loss_weights'
DATA   = Path(project_settings['MUSE_data_folder']) / 'quasars/J0259'
EDGES  = [0, 1.5, 3, 5, 8, 12, 16]
REWEIGHTED = {'positive': 1.0, 'MSE': 1800}

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def ring_ratios(ob) -> dict:
    ''' {name: [model / (data - background) per annulus of EDGES]} for A and B, after SimulateField() '''
    data  = (ob.cube_sparse - ob.background_sparse.view(-1, 1, 1)).cpu().numpy()
    model = ob.simulated_sparse.cpu().numpy()
    valid = ob.valid_mask.cpu().numpy().squeeze().astype(bool) & np.isfinite(data).all(0)
    yy, xx = np.mgrid[:data.shape[-2], :data.shape[-1]]
    table, ratios = ob.sources_table, {}
    for ID, row in table.iterrows():
        others = np.zeros_like(valid)
        for ID_other, other in table.iterrows():
            if ID_other != ID:
                others |= np.hypot(xx - other['x_peak'], yy - other['y_peak']) < 12
        r = np.hypot(xx - row['x_peak'], yy - row['y_peak'])
        rings = [valid & ~others & (r >= a) & (r < b) for a, b in zip(EDGES[:-1], EDGES[1:])]
        ratios[ob._label(ID)] = [float(model[:, ring].sum() / data[:, ring].sum()) for ring in rings]
    return ratios


def load_ob(device):
    ob = MUSEObservation(DATA / 'MUSE.2024-12-05T03_15_37.598.fits.fz', DATA / 'J0259-0901_all.fits', DATA / 'J0259-0901_all.pickle',
                         device=device, faint_NGS_jitter=False)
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

    ob = load_ob(device)

    # ── Validation ────────────────────────────────────────────────────────────────────────────────────────────────────────────
    bad = {'unknown term': {'peak': 1.0}, 'negative': {'MSE': -1.0}, 'NaN': {'log': float('nan')}, 'inf': {'log': float('inf')},
           'boolean': {'positive': True}, 'string': {'positive': '0.5'}, 'not a dict': [('MSE', 900.0)]}
    rejected = []
    for label, value in bad.items():
        try:
            ob.FitPSFModel(fit='astrometry', max_iter=1, loss_weights=value)
        except (ValueError, TypeError):
            rejected.append(label)
    check('invalid loss_weights rejected before any fit', len(rejected) == len(bad) and not ob.fit_history,
          f'rejected {len(rejected)}/{len(bad)}: missing {sorted(set(bad) - set(rejected))}')

    default, changed = ob._compute_fitting_weights(), ob._compute_fitting_weights({'positive': 0.5, 'MSE': np.float32(2700)})
    others = ('MAE', 'log', 'unit_flux', 'LO', 'phase_bump')
    check('_compute_fitting_weights: the given terms replaced, the others at their defaults',
          changed.positive == 0.5 and changed.MSE == 2700.0 and isinstance(changed.MSE, float) and
          all(getattr(changed, t) == getattr(default, t) for t in others) and default.positive == 2.0 and default.MSE == 900.0)

    # ── Default fit, then the re-weighted one, each on a fresh OB (the first SimulateField rewrites the spectra the fit starts from) ──
    record = {'edges': EDGES, 'reweighted': REWEIGHTED}
    for label, loss_weights in (('default', None), ('reweighted', REWEIGHTED)):
        if label != 'default':
            ob.cleanup(); del ob; torch.cuda.empty_cache()
            ob = load_ob(device)
        ob.SimulateField()
        ob.FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100, loss_weights=loss_weights)
        ob.SimulateField()
        record[label] = {'ratios': ring_ratios(ob), 'fit_history': ob.fit_history[-1]['loss_weights'],
                         'FITLOSS': ob._provenance_header().get('FITLOSS'), 'repr_mentions': 'loss weights' in repr(ob)}
        print(f'{label}: ' + '; '.join(f"{name} " + ' '.join(f'{v:.3f}' for v in r) for name, r in record[label]['ratios'].items()), flush=True)

    d, w = record['default'], record['reweighted']
    check('default weights: nothing recorded (fit_history {}, no FITLOSS, not in repr)',
          d['fit_history'] == {} and d['FITLOSS'] is None and not d['repr_mentions'])
    check('re-weighted: recorded in fit_history, repr and FITLOSS',
          w['fit_history'] == {'positive': 1.0, 'MSE': 1800.0} and w['FITLOSS'] == 'positive=1,MSE=1800' and w['repr_mentions'],
          f"FITLOSS {w['FITLOSS']!r}")

    ring = EDGES.index(5) # 5-8 px
    dA, wA = abs(1 - d['ratios']['A'][ring]), abs(1 - w['ratios']['A'][ring])
    check('re-weighted: the 5-8 px ring of A closer to the data', wA < dA, f'|model / data - 1| {dA:.3f} -> {wA:.3f}')
    peaks = {name: w['ratios'][name][0] / d['ratios'][name][0] - 1 for name in ('A', 'B')}
    check('re-weighted: the peaks within 1.5 % of the default fit', max(map(abs, peaks.values())) < 0.015,
          ', '.join(f'{name} {v:+.2%}' for name, v in peaks.items()))
    outer = {fit: max(abs(1 - r[name][i]) for name in ('A', 'B') for i in (EDGES.index(8), EDGES.index(12)))
             for fit, r in (('default', d['ratios']), ('reweighted', w['ratios']))}
    check('re-weighted: the 8-16 px rings not worse (within the run-to-run scatter, 0.03)', outer['reweighted'] < outer['default'] + 0.03,
          f"max |model / data - 1| {outer['default']:.3f} -> {outer['reweighted']:.3f}")

    ob.cleanup()
    (OUTPUT / 'results.json').write_text(json.dumps(record, indent=2))
    print(f'\nresults: {OUTPUT / "results.json"}')
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
