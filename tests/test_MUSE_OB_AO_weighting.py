"""
FitPSFModel(AO_weight=..., λ_weights=...): weighting the fit towards the AO-corrected region (0.25 r_c < r < r_c around the fitted
sources, r_c = λ / (2 DM pitch)) and per sparse wavelength, on the quasar J0259-0901 with the sources A and B of
examples/MUSE_quasar_example.py, as there: SimulateField(), FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100),
SimulateField(), with the default faint-NGS jitter.

Checked:
  - validation: wrong number of λ weights, a wavelength far from every sparse one, negative / all-zero weights, a negative / boolean / NaN
    AO_weight, all rejected before any fit;
  - the weights: {928: 0} gives the reddest sparse bin weight 0 (the others 1, mean-normalized in FitWeights.spectral); the AO map is
    AO_weight inside 0.25-1 r_c of the fitted sources and 1 elsewhere, mean 1; r_c is 9.1 px at 485 nm and 17.4 px at 928 nm;
  - the fit with AO_weight=4, λ_weights={928: 0} against the default one: over 485-860 nm, model / data of A in 0.5-1 r_c (the dip) and
    in 1-1.5 r_c (the shoulder) closer to 1, the cores of A and B within 2 %;
  - provenance: fit_history, repr and the FITLOSS card (ASCII, written to a FITS header).

Ratios are model / (data - background) summed over rings of r / r_c per sparse wavelength (the other sources masked within 9 px).
Results: tests/runs/OB_AO_weighting/results.json. ~2 min, a few GB of GPU memory.
Run:  python tests/test_MUSE_OB_AO_weighting.py [--device cuda:0]
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tiptorch._config import project_settings
from tools.observations import MUSEObservation

OUTPUT = Path(__file__).resolve().parent / 'runs' / 'OB_AO_weighting'
DATA   = Path(project_settings['MUSE_data_folder']) / 'quasars/J0259'
WEIGHTED = {'AO_weight': 4, 'λ_weights': {928: 0}}

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def load_ob(device):
    ob = MUSEObservation(DATA / 'MUSE.2024-12-05T03_15_37.598.fits.fz', DATA / 'J0259-0901_all.fits', DATA / 'J0259-0901_all.pickle', device=device)
    ob.verbose = False
    ob.DetectSources(nsigma=35, threshold='auto')
    ob.NameSources({0: 'A', 1: 'B'})
    ob._ensure_model()
    return ob


def rings(ob) -> dict:
    ''' {name: (core 0-0.15 r_c, dip 0.5-1 r_c, shoulder 1-1.5 r_c)}: model / (data - bg) averaged over the sparse wavelengths < 870 nm '''
    data  = (ob.cube_sparse - ob.background_sparse.view(-1, 1, 1)).cpu().numpy()
    model = ob.simulated_sparse.cpu().numpy()
    valid = ob.valid_mask.cpu().numpy().squeeze().astype(bool) & np.isfinite(data).all(0)
    r_c, λ = ob._control_radius().cpu().numpy(), np.ravel(ob.λ_sparse)
    yy, xx = np.mgrid[:data.shape[-2], :data.shape[-1]]
    table, out = ob.sources_table, {}
    for ID, row in table.iterrows():
        others = np.zeros_like(valid)
        for ID_other, other in table.iterrows():
            if ID_other != ID:
                others |= np.hypot(xx - other['x_peak'], yy - other['y_peak']) < 9
        r = np.hypot(xx - row['x_peak'], yy - row['y_peak'])
        per_ring = []
        for a, b in ((0, 0.15), (0.5, 1.0), (1.0, 1.5)):
            ratios = [model[l][m].sum() / data[l][m].sum() for l in range(len(λ)) if λ[l] < 870
                      for m in [valid & ~others & (r >= a * r_c[l]) & (r < b * r_c[l])] if m.sum() > 3]
            per_ring.append(float(np.mean(ratios)))
        out[ob._label(ID)] = per_ring
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    ob = load_ob(device)
    λ_sparse = np.round(np.ravel(ob.λ_sparse)).astype(int).tolist()

    # ── Validation ────────────────────────────────────────────────────────────────────────────────────────────────────────────
    bad = {'6 λ weights': {'λ_weights': [1] * 6}, 'λ far from the sparse ones': {'λ_weights': {600: 0}}, 'negative λ weight': {'λ_weights': {928: -1}},
           'all λ weights 0': {'λ_weights': [0] * len(λ_sparse)}, 'NaN λ weight': {'λ_weights': {928: float('nan')}},
           'negative AO_weight': {'AO_weight': -1}, 'boolean AO_weight': {'AO_weight': True}, 'NaN AO_weight': {'AO_weight': float('nan')}}
    rejected = []
    for label, kwargs in bad.items():
        try:
            ob.FitPSFModel(fit='astrometry', max_iter=1, **kwargs)
        except (ValueError, TypeError):
            rejected.append(label)
    check('invalid λ_weights / AO_weight rejected before any fit', len(rejected) == len(bad) and not ob.fit_history,
          f'rejected {len(rejected)}/{len(bad)}, missing {sorted(set(bad) - set(rejected))}')

    # ── The weights ───────────────────────────────────────────────────────────────────────────────────────────────────────────
    resolved = ob._valid_λ_weights({928: 0})
    w = ob._compute_fitting_weights(None, **WEIGHTED)
    spectral = w.spectral[0].flatten().cpu().numpy()
    check('{928: 0}: the reddest sparse bin at 0, the others equal, mean 1', resolved == [1.0] * (len(λ_sparse) - 1) + [0.0]
          and spectral[-1] == 0 and np.allclose(spectral[:-1], spectral[0]) and abs(spectral.mean() - 1) < 1e-6, f'sparse λ {λ_sparse} nm')
    r_c = ob._control_radius().cpu().numpy()
    pix = w.pixel.cpu().numpy()
    inside = pix > pix.min() * 1.5
    check('AO map: AO_weight inside 0.25-1 r_c, 1 elsewhere, mean 1; r_c from 9.1 to 17.4 px',
          abs(pix.mean() - 1) < 1e-4 and np.allclose(pix.max() / pix.min(), 4, rtol=1e-4) and inside.any()
          and abs(r_c[0] - 9.1) < 0.1 and abs(r_c[-1] - 17.4) < 0.1, f'r_c {np.round(r_c, 1).tolist()} px, {inside.mean():.2%} of the voxels boosted')
    check('AO_weight=1 and no λ_weights: the default loss (no pixel map, uniform spectral weights)',
          ob._compute_fitting_weights().pixel is None and torch.all(ob._compute_fitting_weights().spectral == 1))

    # ── Default fit, then the weighted one, each on a fresh OB ────────────────────────────────────────────────────────────────
    record = {'λ_sparse': λ_sparse, 'r_c': r_c.tolist(), 'weighted': {'AO_weight': 4, 'λ_weights': resolved}}
    for label, kwargs in (('default', {}), ('weighted', WEIGHTED)):
        if label != 'default':
            ob.cleanup(); del ob; torch.cuda.empty_cache()
            ob = load_ob(device)
        ob.SimulateField()
        ob.FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100, **kwargs)
        ob.SimulateField()
        record[label] = {'rings': rings(ob), 'fit_history': {k: v for k, v in ob.fit_history[-1].items() if k != 'time'},
                         'FITLOSS': ob._provenance_header().get('FITLOSS'), 'repr': 'AO_weight=4' in repr(ob)}
        print(f'{label}: ' + '; '.join(f'{n} core {r[0]:.3f} dip {r[1]:.3f} shoulder {r[2]:.3f}' for n, r in record[label]['rings'].items()), flush=True)

    d, w_ = record['default']['rings'], record['weighted']['rings']
    check('the dip of A (0.5-1 r_c, 485-860 nm) closer to the data', abs(1 - w_['A'][1]) < abs(1 - d['A'][1]) - 0.03,
          f"{d['A'][1]:.3f} -> {w_['A'][1]:.3f}")
    check('the shoulder of A (1-1.5 r_c) closer to the data', abs(1 - w_['A'][2]) < abs(1 - d['A'][2]) - 0.05,
          f"{d['A'][2]:.3f} -> {w_['A'][2]:.3f}")
    cores = {n: w_[n][0] / d[n][0] - 1 for n in ('A', 'B')}
    check('the cores of A and B within 2 % of the default fit', max(map(abs, cores.values())) < 0.02,
          ', '.join(f'{n} {v:+.2%}' for n, v in cores.items()))

    entry, FITLOSS = record['weighted']['fit_history'], record['weighted']['FITLOSS']
    header = ob._provenance_header()
    buffer = io.BytesIO(); fits.PrimaryHDU(header=header).writeto(buffer)
    check('provenance: fit_history, repr and an ASCII FITLOSS card; nothing for the default fit',
          entry['AO_weight'] == 4 and entry['λ_weights'] == resolved and record['weighted']['repr']
          and FITLOSS == 'AO_weight=4,lambda_weights=1/1/1/1/1/1/0' and record['default']['FITLOSS'] is None
          and not record['default']['repr'], f'FITLOSS {FITLOSS!r}')
    ob.cleanup()

    (OUTPUT / 'results.json').write_text(json.dumps(record, indent=2, default=str, ensure_ascii=False))
    print(f'\nresults: {OUTPUT / "results.json"}')
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
