"""
Weighting of the fit loss of MUSEObservation.FitPSFModel, on the quasar J0259-0901 with the sources A and B of
examples/MUSE_quasar_example.py, as there: SimulateField(), FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100),
SimulateField(). Each weighted fit is compared with a default fit, each on a fresh OB (the first SimulateField rewrites the spectra the
fit starts from):
  AO region     AO_weight=4, λ_weights={928: 0}: weighting towards the AO-corrected region (0.25 r_c < r < r_c around the fitted sources,
                r_c = λ / (2 DM pitch)) and per sparse wavelength, with the default faint-NGS jitter;
  loss terms    loss_weights={'positive': 1.0, 'MSE': 1800}: re-weighting the terms of the loss, without the faint-NGS jitter
                (faint_NGS_jitter=False): with it, the 5-8 px ring of A varies by +-8 % from run to run at equal loss, too much to compare
                weightings.

Checked:
  - validation: wrong number of λ weights, a wavelength far from every sparse one, negative / all-zero / NaN λ weights, a negative /
    boolean / NaN AO_weight; unknown loss terms, negative / non-finite / boolean / string weights and non-dict values: all rejected before
    any fit;
  - the weights: {928: 0} gives the reddest sparse bin weight 0 (the others 1, mean-normalized in FitWeights.spectral); the AO map is
    AO_weight inside 0.25-1 r_c of the fitted sources and 1 elsewhere, mean 1; r_c is 9.1 px at 485 nm and 17.4 px at 928 nm;
    _compute_fitting_weights(loss_weights) replaces the given terms and keeps the others at their defaults;
  - AO region against the default fit: over 485-860 nm, model / data of A in 0.5-1 r_c (the dip) and in 1-1.5 r_c (the shoulder) closer
    to 1, the cores of A and B within 2 %;
  - loss terms against the default fit: the 5-8 px ring of A closer to the data (by 1.5-6 points over 7-8 % under, varying from run to
    run), the peaks of A and B within 1.5 % (they move by 0.3-1 %, varying from run to run), the 8-16 px rings not worse than the
    run-to-run scatter (their worst ring varies by ~0.02 between identical runs);
  - provenance: fit_history, repr and the FITLOSS card (ASCII, written to a FITS header), none of them for the default weights.

Ratios are model / (data - background) summed over rings around a source, the other sources masked: in units of r_c per sparse
wavelength (averaged over the sparse wavelengths < 870 nm) for the AO region, in pixels (summed over the sparse wavelengths) for the loss
terms. Results: tests/runs/OB_fit_weighting/results.json. ~4 min (four fits), a few GB of GPU memory.
Run:  python tests/test_MUSE_OB_fit_weighting.py [--device cuda:0]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

from _common import check, finish, load_J0259

OUTPUT     = Path(__file__).resolve().parent / 'runs' / 'OB_fit_weighting'
AO_REGION  = {'AO_weight': 4, 'λ_weights': {928: 0}}
LOSS_TERMS = {'positive': 1.0, 'MSE': 1800}
EDGES      = [0, 1.5, 3, 5, 8, 12, 16] # [px], the rings of the loss-terms comparison


def ring_ratios(ob, rings, mask_radius, r_c_units=False, λ_max=np.inf) -> dict:
    ''' {name: [model / (data - bg) per ring (a, b)]} after SimulateField(), the other sources masked within mask_radius px. In pixels:
        summed over the sparse wavelengths; in units of r_c: the mean over the sparse wavelengths < λ_max of the per-wavelength ratios '''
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
                others |= np.hypot(xx - other['x_peak'], yy - other['y_peak']) < mask_radius
        r = np.hypot(xx - row['x_peak'], yy - row['y_peak'])
        if r_c_units:
            out[ob._label(ID)] = [float(np.mean([model[l][m].sum() / data[l][m].sum() for l in range(len(λ)) if λ[l] < λ_max
                                                 for m in [valid & ~others & (r >= a * r_c[l]) & (r < b * r_c[l])] if m.sum() > 3]))
                                  for a, b in rings]
        else:
            out[ob._label(ID)] = [float(model[:, m].sum() / data[:, m].sum()) for a, b in rings for m in [valid & ~others & (r >= a) & (r < b)]]
    return out


def fit(ob, **kwargs):
    ob.SimulateField()
    ob.FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100, **kwargs)
    ob.SimulateField()


def renew(ob, device, **kwargs):
    ob.cleanup(); del ob; torch.cuda.empty_cache()
    return load_J0259(device, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    ob = load_J0259(device)
    λ_sparse = np.round(np.ravel(ob.λ_sparse)).astype(int).tolist()

    # ── Validation ────────────────────────────────────────────────────────────────────────────────────────────────────────────
    bad = {'6 λ weights': {'λ_weights': [1] * 6}, 'λ far from the sparse ones': {'λ_weights': {600: 0}}, 'negative λ weight': {'λ_weights': {928: -1}},
           'all λ weights 0': {'λ_weights': [0] * len(λ_sparse)}, 'NaN λ weight': {'λ_weights': {928: float('nan')}},
           'negative AO_weight': {'AO_weight': -1}, 'boolean AO_weight': {'AO_weight': True}, 'NaN AO_weight': {'AO_weight': float('nan')}}
    bad |= {f'loss_weights: {label}': {'loss_weights': value} for label, value in {
            'unknown term': {'peak': 1.0}, 'negative': {'MSE': -1.0}, 'NaN': {'log': float('nan')}, 'inf': {'log': float('inf')},
            'boolean': {'positive': True}, 'string': {'positive': '0.5'}, 'not a dict': [('MSE', 900.0)]}.items()}
    rejected = []
    for label, kwargs in bad.items():
        try:
            ob.FitPSFModel(fit='astrometry', max_iter=1, **kwargs)
        except (ValueError, TypeError):
            rejected.append(label)
    check('invalid λ_weights / AO_weight / loss_weights rejected before any fit', len(rejected) == len(bad) and not ob.fit_history,
          f'rejected {len(rejected)}/{len(bad)}, missing {sorted(set(bad) - set(rejected))}')

    # ── The weights ───────────────────────────────────────────────────────────────────────────────────────────────────────────
    resolved = ob._valid_λ_weights({928: 0})
    w = ob._compute_fitting_weights(None, **AO_REGION)
    spectral = w.spectral[0].flatten().cpu().numpy()
    check('{928: 0}: the reddest sparse bin at 0, the others equal, mean 1', resolved == [1.0] * (len(λ_sparse) - 1) + [0.0]
          and spectral[-1] == 0 and np.allclose(spectral[:-1], spectral[0]) and abs(spectral.mean() - 1) < 1e-6, f'sparse λ {λ_sparse} nm')
    r_c = ob._control_radius().cpu().numpy()
    pix = w.pixel.cpu().numpy()
    inside = pix > pix.min() * 1.5
    check('AO map: AO_weight inside 0.25-1 r_c, 1 elsewhere, mean 1; r_c from 9.1 to 17.4 px',
          abs(pix.mean() - 1) < 1e-4 and np.allclose(pix.max() / pix.min(), 4, rtol=1e-4) and inside.any()
          and abs(r_c[0] - 9.1) < 0.1 and abs(r_c[-1] - 17.4) < 0.1, f'r_c {np.round(r_c, 1).tolist()} px, {inside.mean():.2%} of the voxels boosted')
    default = ob._compute_fitting_weights()
    check('AO_weight=1 and no λ_weights: the default loss (no pixel map, uniform spectral weights)',
          default.pixel is None and torch.all(default.spectral == 1))
    changed = ob._compute_fitting_weights({'positive': 0.5, 'MSE': np.float32(2700)})
    check('_compute_fitting_weights(loss_weights): the given terms replaced, the others at their defaults',
          changed.positive == 0.5 and changed.MSE == 2700.0 and isinstance(changed.MSE, float) and
          all(getattr(changed, t) == getattr(default, t) for t in ('MAE', 'log', 'unit_flux', 'LO', 'phase_bump'))
          and default.positive == 2.0 and default.MSE == 900.0)

    # ── AO region: the default fit, then the weighted one ─────────────────────────────────────────────────────────────────────
    record = {'AO_region': {'λ_sparse': λ_sparse, 'r_c': r_c.tolist(), 'weights': {'AO_weight': 4, 'λ_weights': resolved}}}
    rings_r_c = ((0, 0.15), (0.5, 1.0), (1.0, 1.5)) # core, dip, shoulder
    for label, kwargs in (('default', {}), ('weighted', AO_REGION)):
        if label != 'default':
            ob = renew(ob, device)
        fit(ob, **kwargs)
        record['AO_region'][label] = {'rings': ring_ratios(ob, rings_r_c, mask_radius=9, r_c_units=True, λ_max=870),
                                      'fit_history': {k: v for k, v in ob.fit_history[-1].items() if k != 'time'},
                                      'FITLOSS': ob._provenance_header().get('FITLOSS'), 'repr': 'AO_weight=4' in repr(ob)}
        print(f'AO region, {label}: ' + '; '.join(f'{n} core {r[0]:.3f} dip {r[1]:.3f} shoulder {r[2]:.3f}'
                                                  for n, r in record['AO_region'][label]['rings'].items()), flush=True)

    d, w_ = record['AO_region']['default']['rings'], record['AO_region']['weighted']['rings']
    check('AO region: the dip of A (0.5-1 r_c, 485-860 nm) closer to the data', abs(1 - w_['A'][1]) < abs(1 - d['A'][1]) - 0.03,
          f"{d['A'][1]:.3f} -> {w_['A'][1]:.3f}")
    check('AO region: the shoulder of A (1-1.5 r_c) closer to the data', abs(1 - w_['A'][2]) < abs(1 - d['A'][2]) - 0.05,
          f"{d['A'][2]:.3f} -> {w_['A'][2]:.3f}")
    cores = {n: w_[n][0] / d[n][0] - 1 for n in ('A', 'B')}
    check('AO region: the cores of A and B within 2 % of the default fit', max(map(abs, cores.values())) < 0.02,
          ', '.join(f'{n} {v:+.2%}' for n, v in cores.items()))

    d, w_ = record['AO_region']['default'], record['AO_region']['weighted']
    buffer = io.BytesIO(); fits.PrimaryHDU(header=ob._provenance_header()).writeto(buffer)
    check('AO region provenance: fit_history, repr and an ASCII FITLOSS card; nothing for the default fit',
          w_['fit_history']['AO_weight'] == 4 and w_['fit_history']['λ_weights'] == resolved and w_['repr']
          and w_['FITLOSS'] == 'AO_weight=4,lambda_weights=1/1/1/1/1/1/0' and d['FITLOSS'] is None and not d['repr'], f"FITLOSS {w_['FITLOSS']!r}")

    # ── Loss terms: the default fit, then the re-weighted one, without the faint-NGS jitter ───────────────────────────────────
    record['loss_terms'] = {'edges': EDGES, 'weights': LOSS_TERMS}
    rings_px = list(zip(EDGES[:-1], EDGES[1:]))
    for label, loss_weights in (('default', None), ('reweighted', LOSS_TERMS)):
        ob = renew(ob, device, faint_NGS_jitter=False)
        fit(ob, loss_weights=loss_weights)
        record['loss_terms'][label] = {'ratios': ring_ratios(ob, rings_px, mask_radius=12), 'fit_history': ob.fit_history[-1]['loss_weights'],
                                       'FITLOSS': ob._provenance_header().get('FITLOSS'), 'repr': 'loss weights' in repr(ob)}
        print(f'loss terms, {label}: ' + '; '.join(f"{name} " + ' '.join(f'{v:.3f}' for v in r)
                                                   for name, r in record['loss_terms'][label]['ratios'].items()), flush=True)
    ob.cleanup()

    d, w_ = record['loss_terms']['default'], record['loss_terms']['reweighted']
    check('loss terms provenance: nothing for the default weights (fit_history {}, no FITLOSS, not in repr)',
          d['fit_history'] == {} and d['FITLOSS'] is None and not d['repr'])
    check('loss terms provenance: recorded in fit_history, repr and FITLOSS',
          w_['fit_history'] == {'positive': 1.0, 'MSE': 1800.0} and w_['FITLOSS'] == 'positive=1,MSE=1800' and w_['repr'], f"FITLOSS {w_['FITLOSS']!r}")

    ring = EDGES.index(5) # 5-8 px
    dA, wA = abs(1 - d['ratios']['A'][ring]), abs(1 - w_['ratios']['A'][ring])
    check('loss terms: the 5-8 px ring of A closer to the data', wA < dA, f'|model / data - 1| {dA:.3f} -> {wA:.3f}')
    peaks = {name: w_['ratios'][name][0] / d['ratios'][name][0] - 1 for name in ('A', 'B')}
    check('loss terms: the peaks within 1.5 % of the default fit', max(map(abs, peaks.values())) < 0.015,
          ', '.join(f'{name} {v:+.2%}' for name, v in peaks.items()))
    outer = {label: max(abs(1 - r[name][i]) for name in ('A', 'B') for i in (EDGES.index(8), EDGES.index(12)))
             for label, r in (('default', d['ratios']), ('reweighted', w_['ratios']))}
    check('loss terms: the 8-16 px rings not worse (within the run-to-run scatter, 0.03)', outer['reweighted'] < outer['default'] + 0.03,
          f"max |model / data - 1| {outer['default']:.3f} -> {outer['reweighted']:.3f}")

    (OUTPUT / 'results.json').write_text(json.dumps(record, indent=2, default=str, ensure_ascii=False))
    print(f'\nresults: {OUTPUT / "results.json"}')
    finish()


if __name__ == '__main__':
    main()
