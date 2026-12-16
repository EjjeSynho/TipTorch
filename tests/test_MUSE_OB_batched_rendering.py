"""
Rendering of the sparse field in batches of sources within a memory limit (tools/batched_rendering.py), on a crowded field: the 64
sources of an ω Cen cube closest to the field centre (they overlap), 7 sparse wavelengths, 111 px PSFs.

Checked:
  - the one-shot code is unchanged: simulate_sparse and the loss against the formulas they had before the batching (kept below), with
    equal and unequal source weights, wavelength weights and the AO-region pixel weights;
  - without gradients: the field, the raw PSFs and the flux normalization rendered in batches of sources equal the one-shot ones;
  - with gradients: BatchedField.loss in batches gives the loss and the gradient of the one-shot loss, for an astrometry fit, a fit of all
    the parameters, a fit of a subset of the sources and through the calibrator network (FineTuneCalibrator);
  - memory: under a memory limit the batches are sized to it and the peak memory stays under the limit, where the one-shot gradient
    does not; after an out-of-memory error (a hard cap on the process) the batches are halved and the result is the same;
  - FitPSFModel in batches ends at the loss and the astrometry of the one-shot fit;
  - full spectrum: PSFModelNFM.SimulateSpectralRange(Interpolated) with several sources per call (src_batch_size) gives the PSFs of
    one source per call, and MUSEObservation reduces the sources per call to fit a memory limit; simulate_full gives the same field
    when it is called again (it used to add to the previous one);
  - disentangling (disentangle_flux on the normal equations of the fit, accumulated over bands of the field): the linear solver
    against a float64 least-squares fit with the matrix of the field (pixel weights, a crop, a fixed background, a regularization
    towards a prior); the equations do not depend on the bands; the non-linear solver gives non-negative spectra at a χ² not above
    the clipped linear ones; a wavelength without valid pixels gets zero fluxes; the memory stays far below the matrix of the field;
    the full spectrum under a memory limit gives the same spectra within the limit;
  - PSFModelNFM.SetWavelengths no longer takes a view of the current wavelengths for the current ones.

Needs the ω Cen data of project_config.json (see tests/omega_cen_prediction.py) and ~12 GB of GPU memory, ~3 min.
Run:  python tests/test_MUSE_OB_batched_rendering.py [--device cuda:0]
"""
import argparse
import gc
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch
from scipy.ndimage import binary_erosion

sys.path.append(str(Path(__file__).resolve().parents[1]))

from tests.omega_cen_prediction import load_observation
import tools.batched_rendering as batching
from tools.batched_rendering import BatchedField, GB, normal_equations
from tools.multisources import add_ROIs
from tools.observations import _weighted_gram

CUBE  = 'DATACUBEFINALexpcombine_20200224T050448_7388e773.fits'
N_SRC = 64

from _common import check, finish

rel = lambda a, b: float((a - b).norm() / b.norm())


# ------------------------------------------------------------------ the one-shot formulas before the batching (commit 35cbee6)
def reference_field(ob, x, subset):
    model  = ob.PSF_model
    x_dict = model.inputs_manager.unstack(x, include_all=True, update=True) if x is not None else model.inputs_manager.to_dict()
    all_selected = len(subset.ids) == ob.N_src
    F_norm = x_dict['F_norm'] if all_selected else x_dict['F_norm'][subset.ids]
    PSFs_  = model(x_dict, src_ids=None if all_selected else subset.ids)
    flux_normalization = F_norm.view(-1, 1) * model.evaluate_splines(model.inputs_manager['F_norm_λ_ctrl'], model.λ_sim_normed)
    PSFs = PSFs_ * (flux_normalization * subset.spectra_sparse).view(-1, ob.N_wvl, 1, 1)
    return add_ROIs(ob.canvas_sparse * 0.0, PSFs, subset.slices_local, subset.slices_global), PSFs_, flux_normalization


def reference_loss(ob, x, w):
    data, pred = ob.cube_sparse, reference_field(ob, x, w.subset)[0]
    diff = data - pred
    weights = w.spectral * w.per_src.view(-1, 1, 1, 1)
    if w.pixel is not None:
        weights = weights * w.pixel
    residuals = diff * weights # one weighted copy of the field per fitted source
    MSE_loss = residuals.pow(2).mean() * w.MSE
    MAE_loss = residuals.abs().mean()  * w.MAE
    eps = data.detach().amax().clamp(min=1e-10) * 1e-5
    log_diff = torch.log(data.clamp(min=eps)) - torch.log(pred.clamp(min=eps))
    log_loss = (log_diff * weights).pow(2).mean() * w.log
    F_penalty = (ob.PSF_model.inputs_manager['F_ctrl'] - 1.0).abs().mean()
    force_positive_diff = torch.nn.functional.relu(-diff).mean()
    PSF_loss = (MSE_loss + MAE_loss + log_loss) * w.total + F_penalty * w.unit_flux + force_positive_diff * w.positive
    return ob._loss_LO(w) + PSF_loss + ob._loss_wing()


# ------------------------------------------------------------------ helpers
def fit_vector(ob, params):
    """ The stacked vector of the parameters `params` (None: all the optimizable ones), as OptimizePSFModel selects them, and a restore function """
    model = ob.PSF_model
    all_names, optimizable = model.get_param_names(), model.get_optimizable_param_names()
    values  = {name: model.inputs_manager[name].detach().clone() for name in all_names}
    include = optimizable if params is None else [p for p in params if p in optimizable]
    model.inputs_manager.set_optimizable(all_names, False)
    model.inputs_manager.set_optimizable(include, True)
    x = model.inputs_manager.stack().clone()

    def restore():
        for name, value in values.items():
            model.inputs_manager[name] = value.clone()
        model.inputs_manager.set_optimizable(all_names, False)
        model.inputs_manager.set_optimizable(optimizable, True)
        _ = model.inputs_manager.stack()
    return x, restore


def value_and_grad(loss_fn, x):
    x = x.detach().clone().requires_grad_(True)
    loss = loss_fn(x)
    return float(loss.detach()), torch.autograd.grad(loss, x)[0]


def peak_memory(fn, device):
    """ (result, peak memory of the process on the device [GB]) """
    gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    out = fn()
    return out, torch.cuda.max_memory_allocated(device) / GB


def load_ob(device):
    ob = load_observation(CUBE, device)
    ob.verbose = False
    table = ob.sources_table
    r = np.hypot(table['x_peak'] - ob.field_center[0, 0], table['y_peak'] - ob.field_center[0, 1])
    ob.sources_table = table.loc[r.sort_values().index[:N_SRC]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ob._ensure_model()
    return ob


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args   = parser.parse_args()
    device = torch.device(args.device)
    cuda   = device.type == 'cuda'

    ob    = load_ob(device)
    initial_floor = ob.background_floor.clone()
    check("automatic sparse floor before disentangling", torch.equal(ob.GetBackground().flatten(), initial_floor))
    ob.background_floor = None # the reference loss below is for a fit to the original cube
    model = ob.PSF_model
    IDs   = ob.sources_table.index.to_numpy()
    print(f"{ob.N_src} sources, {ob.N_wvl} wavelengths, {ob.PSF_size} px PSFs, field {tuple(ob.cube_sparse.shape[-2:])}", flush=True)

    # ---------------------------------------------------------------- the one-shot code against the previous formulas
    def weights_for(setting):
        ob.sources_table['weight'] = 1.0
        if setting in ('unequal', 'subset'):
            ob.sources_table.loc[IDs[::3], 'weight'] = 2.5
            ob.sources_table.loc[IDs[1::5], 'weight'] = 0.3
        if setting == 'subset':
            ob.sources_table.loc[IDs[2::4], 'weight'] = 0.0
        ob._ensure_sources()
        if setting == 'unequal':
            return ob._compute_fitting_weights({'MSE': 1800, 'positive': 1.0}, {928: 0.25, 485: 2.0}, 4.0)
        return ob._compute_fitting_weights(None, None, 1.0)

    field_loss = lambda w: (lambda field: ob.loss(field, w))
    one_shot   = lambda w: (lambda x: ob.loss(ob.simulate_sparse(x, w.subset)[0], w))

    for setting in ('equal', 'unequal', 'subset'):
        w = weights_for(setting)
        x, restore = fit_vector(ob, None)
        L_ref, g_ref = value_and_grad(lambda x_: reference_loss(ob, x_, w), x)
        L_new, g_new = value_and_grad(one_shot(w), x)
        restore()
        check(f"one-shot loss and gradient as before the batching, {setting} weights ({len(w.subset)} fitted sources)",
              abs(L_new - L_ref) < 2e-5 * abs(L_ref) and rel(g_new, g_ref) < 1e-4, f"loss {L_new:.6f} vs {L_ref:.6f}, gradient rel. error {rel(g_new, g_ref):.1e}")

    # ---------------------------------------------------------------- without gradients
    w = weights_for('equal')
    with torch.no_grad():
        field_ref, PSFs_ref, norm_ref = reference_field(ob, None, ob.sources.select(None))
        for n_src in (10, 7, 1):
            if n_src == 1: # the smallest batches, on a few sources
                subset = ob.sources.select(list(range(5)))
                ref = reference_field(ob, None, subset)
            else:
                subset, ref = None, (field_ref, PSFs_ref, norm_ref)
            out = BatchedField(ob, subset, N_src_per_batch=n_src).render(return_PSFs=True)
            errors = [rel(a, b) for a, b in zip(out, ref)]
            check(f"field, PSFs and flux normalization in batches of {n_src} sources", max(errors) < 1e-5,
                  'rel. errors ' + ', '.join(f'{e:.1e}' for e in errors))
        check("simulate_sparse without gradients gives the same field", rel(ob.simulate_sparse()[0], field_ref) < 1e-6)

    # ---------------------------------------------------------------- with gradients
    for name, params, setting, n_src in (('astrometry', ['dx_ctrl', 'dy_ctrl'], 'equal', 10),
                                         ('all parameters', None, 'equal', 10),
                                         ('all parameters, unequal weights', None, 'unequal', 16),
                                         ('all parameters, subset of the sources', None, 'subset', 9),
                                         ('astrometry, one source per batch', ['dx_ctrl', 'dy_ctrl'], 'equal', 1)):
        w = weights_for(setting)
        x, restore = fit_vector(ob, params)
        L_ref, g_ref = value_and_grad(one_shot(w), x)
        batched = BatchedField(ob, w.subset, N_src_per_batch=n_src)
        L, g = value_and_grad(lambda x_: batched.loss(x_, field_loss(w)), x)
        restore()
        check(f"loss and gradient in batches of {n_src} sources: {name}",
              abs(L - L_ref) < 2e-5 * abs(L_ref) and rel(g, g_ref) < 1e-4, f"loss {L:.6f} vs {L_ref:.6f}, gradient rel. error {rel(g, g_ref):.1e}")

    # ---------------------------------------------------------------- memory
    w = weights_for('equal')
    if cuda:
        x, restore = fit_vector(ob, None)
        (L_ref, g_ref), peak_one_shot = peak_memory(lambda: value_and_grad(one_shot(w), x), device)
        limit = ob.memory_limit = torch.cuda.memory_allocated(device) / GB + 2.0 # 2 GB above the data and the model
        batched = BatchedField(ob, w.subset)
        (L, g), peak = peak_memory(lambda: value_and_grad(lambda x_: batched.loss(x_, field_loss(w)), x), device)
        ob.memory_limit = None
        n_src = batched.sources_per_batch(True)
        check("batches sized to the memory limit: peak memory under the limit, same loss and gradient",
              peak < limit < peak_one_shot and 1 < n_src < len(w.subset) and abs(L - L_ref) < 2e-5 * abs(L_ref) and rel(g, g_ref) < 1e-4,
              f"limit {limit:.2f} GB: {n_src} sources per batch, peak {peak:.2f} GB (one shot {peak_one_shot:.2f} GB), gradient rel. error {rel(g, g_ref):.1e}")

        # A limit everything fits under: one batch, the one-shot path
        check("one batch when everything fits", BatchedField(ob, w.subset).sources_per_batch(True) == len(w.subset)
              or torch.cuda.mem_get_info(device)[0] / GB < 40, 'skipped: less than 40 GB free' if torch.cuda.mem_get_info(device)[0] / GB < 40 else '')

        # Out of memory: a hard cap on the process below what one batch of all the sources needs
        total = torch.cuda.mem_get_info(device)[1] / GB
        gc.collect(); torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_allocated(device) / GB + 3.0) / total, device)
        try:
            batched = BatchedField(ob, w.subset, N_src_per_batch=len(w.subset))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                L, g = value_and_grad(lambda x_: batched.loss(x_, field_loss(w)), x)
            n_src = batched.sources_per_batch(True)
            check("out of memory: batches halved until they fit, same loss and gradient",
                  n_src < len(w.subset) and abs(L - L_ref) < 2e-5 * abs(L_ref) and rel(g, g_ref) < 1e-4,
                  f"{len(w.subset)} -> {n_src} sources per batch, gradient rel. error {rel(g, g_ref):.1e}")
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0, device)
        restore()

    # ---------------------------------------------------------------- through the calibrator network (FineTuneCalibrator)
    calibrator = ob.calibrator
    if calibrator is not None and getattr(calibrator, 'bundle_type', None) == 'direct':
        x, restore = fit_vector(ob, None)
        net_params = [p for p in calibrator.net.parameters() if p.requires_grad]
        tel = calibrator.prepare_telemetry(ob.reduced_telemetry)
        to_inputs = lambda x_: ob._calibrator_prediction_to_PSF_inputs(calibrator, x_)

        def network_gradient(loss_of_outputs):
            loss  = loss_of_outputs(calibrator.net(tel))
            grads = torch.autograd.grad(loss, net_params, allow_unused=True)
            return float(loss.detach()), torch.cat([g.flatten() for g in grads if g is not None])

        L_ref, g_ref = network_gradient(lambda out: ob.loss(ob._simulate_sparse_from_calibrator(out, calibrator, w.subset), w))
        batched = BatchedField(ob, w.subset, to_inputs=to_inputs, N_src_per_batch=10)
        L, g = network_gradient(lambda out: batched.loss(out, field_loss(w)))
        restore()
        check("gradient w.r.t. the calibrator network weights in batches of 10 sources",
              abs(L - L_ref) < 2e-5 * abs(L_ref) and rel(g, g_ref) < 1e-4, f"loss {L:.6f} vs {L_ref:.6f}, gradient rel. error {rel(g, g_ref):.1e}")
    else:
        print("calibrator check skipped: no direct calibrator loaded", flush=True)

    # ---------------------------------------------------------------- the fit
    weights_for('equal')
    x, restore = fit_vector(ob, None); restore()
    fits = {}
    for name, n_src in (('one shot', N_SRC), ('batches of 16', 16)):
        ob.FitPSFModel(fit=['astrometry'], repeat=1, max_iter=20, N_src_per_batch=n_src)
        w = ob._compute_fitting_weights(None, None, 1.0)
        with torch.no_grad():
            loss = float(ob.loss(ob.simulate_sparse()[0], w))
        fits[name] = (loss, model.inputs_manager['dx_ctrl'].detach().clone(), model.inputs_manager['dy_ctrl'].detach().clone())
        restore()
    (L_a, dx_a, dy_a), (L_b, dx_b, dy_b) = fits['one shot'], fits['batches of 16']
    shift = max(float((dx_a - dx_b).abs().max()), float((dy_a - dy_b).abs().max()))
    check("FitPSFModel (astrometry, 20 iterations) in batches of 16 sources ends where the one-shot fit does",
          abs(L_a - L_b) < 1e-3 * abs(L_a) and shift < 0.02, f"loss {L_b:.5f} vs {L_a:.5f}, astrometry within {shift:.4f} px "
          f"(shifts up to {float(dx_a.abs().max()):.2f} px)")

    # ---------------------------------------------------------------- full spectrum: batches of sources
    weights_for('equal')
    λ_full = model.λ_full
    kwargs = dict(λ_min=float(λ_full[1000]), λ_max=float(λ_full[1059]), src_ids=list(range(8)), λ_batch_size=25, force_cpu=False) # 60 slices
    for name, simulate, extra in (('every slice', model.SimulateSpectralRange, {}), ('interpolated', model.SimulateSpectralRangeInterpolated, {'λ_stride': 3})):
        ref = simulate(sequential=True, **kwargs, **extra)[0]
        errors = [rel(simulate(**kwargs, **extra, **how)[0], ref) for how in (dict(sequential=False), dict(src_batch_size=3), dict(src_batch_size=8))]
        check(f"full spectrum ({name}): all the sources at once and 3 per call equal one source per call", max(errors) < 1e-5,
              'rel. errors ' + ', '.join(f'{e:.1e}' for e in errors))
    del ref

    if cuda:
        ref = ob._simulate_spectral_range(kwargs['λ_min'], kwargs['λ_max'], λ_batch_size=30, sequential=True, force_cpu=True)[0]
        gc.collect(); torch.cuda.empty_cache()
        ob.memory_limit = torch.cuda.memory_allocated(device) / GB + 1.5
        try:
            (out, _), peak = peak_memory(lambda: ob._simulate_spectral_range(kwargs['λ_min'], kwargs['λ_max'], λ_batch_size=30, sequential=False,
                                                                             force_cpu=True), device)
            check(f"full spectrum, all {ob.N_src} sources requested at once under a memory limit: batches of sources, same PSFs",
                  peak < ob.memory_limit and rel(out, ref) < 1e-5, f"limit {ob.memory_limit:.2f} GB, peak {peak:.2f} GB "
                  f"(at once: ~{ob.N_src * 30 * 11 / 1024:.0f} GB), rel. error {rel(out, ref):.1e}")
        finally:
            ob.memory_limit = None
        del ref, out

    few = ob.sources.select([0, 1])
    first, again, in_range = ob.simulate_full(few, λ_stride=27)[0], ob.simulate_full(few, λ_stride=27)[0], ob.simulate_range(src_subset=few, λ_stride=27)[0]
    check("simulate_full: the same field when called again, the one of simulate_range over the whole spectrum",
          rel(again, first) < 1e-6 and rel(in_range, first) < 1e-6, f"rel. differences {rel(again, first):.1e}, {rel(in_range, first):.1e}")
    del first, again, in_range

    # ---------------------------------------------------------------- disentangling on the normal equations
    with torch.no_grad():
        PSFs = BatchedField(ob).render(return_PSFs=True)[1] * ob._unit_flux_factor(full=False).view(1, -1, 1, 1)
    srcs, data = ob.sources.select(None), ob.cube_sparse
    (H, W), N_λ, N = data.shape[-2:], ob.N_wvl, ob.N_src
    g = torch.Generator().manual_seed(0)
    masked = (torch.rand(N_λ, H, W, generator=g) > 0.05).to(data) # chromatic weights: 5 % of the pixels masked out
    crop   = (slice(H // 6, H - H // 8), slice(W // 8, W - W // 6))
    bg_fix = torch.linspace(3.0, 8.0, N_λ, device=device)
    prior  = (torch.rand(N_λ, N, generator=g) * 50).to(data)
    in_crop = torch.zeros(H, W, device=device)
    in_crop[crop] = 1.0

    def dense_solution(weights=None, fixed_bg=None, flux_reg=0.0, prior=None):
        """ The least-squares fit with the matrix of the field A (one image of the field per source and wavelength), in float64 """
        A = torch.stack([add_ROIs(torch.zeros_like(data), PSFs[k:k + 1], srcs.slices_local[k:k + 1], srcs.slices_global[k:k + 1])
                         for k in range(N)], dim=-1).flatten(1, 2).double() # [N_λ, pixels, N_src]
        y = data.flatten(1).double().unsqueeze(-1)
        if fixed_bg is None:
            A = torch.cat([A, torch.ones_like(A[..., :1])], dim=-1)
        else:
            y = y - fixed_bg.double().view(-1, 1, 1)
        if weights is not None:
            sqrt_w = weights.expand_as(data).flatten(1).double().sqrt().unsqueeze(-1)
            A, y = A * sqrt_w, y * sqrt_w
        if flux_reg > 0: # rows √r·(spectrum − prior)
            rows = flux_reg**0.5 * torch.eye(N, A.shape[-1], dtype=A.dtype, device=device).expand(N_λ, -1, -1)
            A, y = torch.cat([A, rows], dim=1), torch.cat([y, flux_reg**0.5 * prior.double().unsqueeze(-1)], dim=1)
        u = torch.linalg.lstsq(A, y).solution[..., 0]
        return u[:, :N].clamp(min=0), (u[:, -1] if fixed_bg is None else fixed_bg), A.numel() * 4 / GB

    for name, kwargs, reference in (
        ('chromatic pixel weights and a crop',          dict(pixel_weights=masked, field_crop=crop), dense_solution(masked * in_crop)),
        ('a fixed background, regularized to a prior',  dict(fixed_bg=bg_fix, flux_reg=1e-3, flux_prior=prior), dense_solution(None, bg_fix, 1e-3, prior)),
    ):
        field, spectrum, bg = ob.disentangle_flux(srcs, PSFs, data, solver='linear', **kwargs)
        rendered = add_ROIs(torch.zeros_like(data), PSFs * spectrum.T.view(N, N_λ, 1, 1), srcs.slices_local, srcs.slices_global) + bg.view(-1, 1, 1)
        errors = rel(spectrum, reference[0]), rel(bg, reference[1]), rel(field, rendered)
        check(f"disentangling, linear solver with {name}: the float64 fit with the matrix of the field", max(errors) < 1e-5,
              f"rel. errors: spectra {errors[0]:.1e}, background {errors[1]:.1e}, field against its rendering {errors[2]:.1e}")

    G, b, c = normal_equations(PSFs, srcs, data, masked)
    errors, rows_default = [], batching.BAND_ROWS
    try:
        for rows, limit in ((5, None), (H, None), (rows_default, torch.cuda.memory_allocated(device) / GB + 1e6 / GB if cuda else 1e6 / GB)):
            batching.BAND_ROWS = rows # the limit leaves under 1 MB: bands of one row, of fewer wavelengths than N_λ
            errors += [max(rel(G_, G), rel(b_, b)) for G_, b_, _ in [normal_equations(PSFs, srcs, data, masked, memory_limit=limit)]]
    finally:
        batching.BAND_ROWS = rows_default
    A_GB = reference[2]
    check("normal equations: the same in bands of 5 rows, in one band and in bands of a row of a few wavelengths", max(errors) < 1e-10,
          'rel. differences ' + ', '.join(f'{e:.1e}' for e in errors))

    χ2 = lambda field: float((field - data).double().pow(2).sum())
    linear    = ob.disentangle_flux(srcs, PSFs, data, solver='linear')
    nonlinear = ob.disentangle_flux(srcs, PSFs, data, solver='nonlinear', flux_reg=1e-7)
    check("disentangling, non-linear solver: non-negative spectra, χ² not above the one of the clipped linear spectra",
          bool((nonlinear[1] >= 0).all()) and χ2(nonlinear[0]) <= χ2(linear[0]) * (1 + 1e-6),
          f"χ² ratio {χ2(nonlinear[0]) / χ2(linear[0]):.6f}, {int((linear[1] == 0).sum())} of {linear[1].numel()} linear fluxes clipped at 0")

    no_pixels = torch.ones(N_λ, H, W, device=device)
    no_pixels[2] = 0.0
    spectrum = ob.disentangle_flux(srcs, PSFs, data, solver='linear', pixel_weights=no_pixels)[1]
    others   = [i for i in range(N_λ) if i != 2]
    check("disentangling: zero fluxes at a wavelength without valid pixels, the other wavelengths unchanged",
          bool(torch.isfinite(spectrum).all()) and float(spectrum[2].abs().max()) == 0.0 and rel(spectrum[others], linear[1][others]) < 1e-6,
          f"rel. difference of the others {rel(spectrum[others], linear[1][others]):.1e}")

    # ---------------------------------------------------------------- background floor of the fit
    cube, valid_ = ob.cube_sparse.clone(), ob.valid_mask > 0
    w = weights_for('equal')
    with torch.no_grad():
        field_ = ob.simulate_sparse(None, w.subset)[0]
        L_none = float(ob.loss(field_, w))
        core   = ob.sources.spectra_sparse.clone() # initial spectra: averages over the PSF core
        floor  = ob.EstimateBackgroundFloor(fraction=1e-3, margin=30).clone()
        check("the automatic floor matches the default estimator", torch.equal(initial_floor, floor))
        inner  = torch.as_tensor(binary_erosion(valid_.squeeze().cpu().numpy(), structure=np.ones((3, 3)), iterations=30), device=device)
        below  = torch.stack([(cube[i][inner] < floor[i]).float().mean() for i in range(N_λ)])
        check("background floor: the level under which 0.1 % of the pixels of the valid field lie", bool(((below > 5e-4) & (below < 2e-3)).all()),
              f"{100 * float(below.min()):.2f}-{100 * float(below.max()):.2f} % of the pixels below it; floor {[round(v, 2) for v in floor.tolist()]}")

        L_floor = float(ob.loss(field_, w))
        shift   = ob.sources.spectra_sparse - core # the core spectra follow the floor (where the core lies in the valid field)
        ob.background_floor = None
        ob.cube_sparse = cube - floor.view(-1, 1, 1) * valid_
        L_manual = float(ob.loss(field_, w))
        check("background floor: the loss of the fit is the one of the cube minus the floor, the core spectra are lowered by it",
              abs(L_floor - L_manual) < 1e-6 * abs(L_manual) and abs(L_floor - L_none) > 1e-3 * abs(L_none) and
              float((shift.median(dim=0).values + floor).abs().max()) < 1e-4,
              f"loss {L_floor:.6f} vs {L_manual:.6f} (without floor {L_none:.6f}); core spectra shifted by -floor within "
              f"{float((shift.median(dim=0).values + floor).abs().max()):.1e}")

        # A pedestal moves the floor by as much; pixels without data (zeros) do not pull it to zero as they do the minimum
        ob.cube_sparse = (cube + 50.0) * valid_
        holes = inner.flatten().nonzero().squeeze(-1)[:: max(int(inner.sum()) // 40, 1)]
        ob.cube_sparse.view(N_λ, -1)[:, holes] = 0.0
        shifted = ob.EstimateBackgroundFloor(fraction=1e-3, margin=30)
        minimum = torch.stack([ob.cube_sparse[i][inner].min() for i in range(N_λ)])
        check("background floor: follows a pedestal of the cube, whatever its pixels without data",
              float((shifted - floor - 50.0).abs().max()) < 0.1 and float(minimum.abs().max()) == 0.0,
              f"+50 counts with {len(holes)} zero pixels: floor moved by {float((shifted - floor).min()):.2f}..{float((shifted - floor).max()):.2f}, the minimum is 0")
        ob.cube_sparse = cube
        ob.background_floor = None

    # ---------------------------------------------------------------- robust background (bg_mask)
    # A synthetic field of the sources over a constant, then with light the model does not have between the sources (a wide blob)
    truth    = (torch.rand(N_λ, N, generator=g) * 500 + 20).to(data)
    bg_true  = torch.linspace(-6.0, 4.0, N_λ, device=device)
    valid    = ob.valid_mask.squeeze().to(data)
    between  = ob._background_pixels()
    clean    = add_ROIs(torch.zeros_like(data), PSFs * truth.T.view(N, N_λ, 1, 1), srcs.slices_local, srcs.slices_global) + bg_true.view(-1, 1, 1)
    yy, xx   = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    blob     = 30.0 * torch.exp(-((xx - 0.62 * W)**2 + (yy - 0.6 * H)**2) / (2 * 25.0**2))
    share    = float((blob[between] > 1.0).float().mean())
    worst    = lambda bg: float((bg - bg_true).abs().max())

    for solver_ in ('linear', 'nonlinear'):
        _, spectrum, bg = ob.disentangle_flux(srcs, PSFs, clean, solver=solver_, pixel_weights=valid, bg_mask=between)
        check(f"robust background, {solver_} solver: the constant and the fluxes of a synthetic field", worst(bg) < 2e-3 and rel(spectrum, truth) < 1e-3,
              f"background within {worst(bg):.1e}, fluxes rel. error {rel(spectrum, truth):.1e}")

    lsq    = ob.disentangle_flux(srcs, PSFs, clean + blob, solver='linear', pixel_weights=valid)
    robust = ob.disentangle_flux(srcs, PSFs, clean + blob, solver='linear', pixel_weights=valid, bg_mask=between)
    left   = torch.stack([(clean + blob - robust[0])[i][between].median() for i in range(N_λ)])
    check("robust background: light between the sources that the model does not have moves it far less than the least-squares one",
          worst(robust[2]) < 0.25 * worst(lsq[2]) and float(left.abs().max()) < 1e-3,
          f"off by {worst(robust[2]):.2f} against {worst(lsq[2]):.2f} (a blob of 30 counts, above 1 count on {share:.0%} of the pixels between the sources); "
          f"median residual between the sources {float(left.abs().max()):.1e}")

    weights_ = valid.expand(N_λ, H, W).clone()
    weights_[:, : H // 2] = 0.0 # half of the field out of the fit, with wrong data in it
    spoiled  = clean.clone()
    spoiled[:, : H // 2] += 100.0
    half = [k for k, ((y0, y1), _) in enumerate(srcs.slices_global) if y0 >= H // 2] # the sources whose stamp is in the fitted half
    _, spectrum, bg = ob.disentangle_flux(srcs, PSFs, spoiled, solver='linear', pixel_weights=weights_, bg_mask=between)
    check("robust background: pixels of zero weight are left out of the median", worst(bg) < 2e-3 and rel(spectrum[:, half], truth[:, half]) < 1e-3,
          f"background within {worst(bg):.1e}, fluxes of the {len(half)} sources inside the fitted half rel. error {rel(spectrum[:, half], truth[:, half]):.1e}")

    # ---------------------------------------------------------------- background map (bg_map)
    for pixels in (31, 512, 541):
        design = torch.randn(pixels, 17, dtype=torch.float64, device=device)
        weights = torch.linspace(0, 1, pixels, dtype=torch.float64, device=device)
        dense = design.T @ (design * weights[:, None])
        check(f"weighted background matrix with {pixels} pixels", rel(_weighted_gram(design, weights), dense) < 1e-12)

    # A background that is not flat: a plane per wavelength (what the grid of nodes holds exactly), then the blob the constant missed
    bg_map  = {'basis': ob._map_axes(ob._map_shape(), H, W), 'pixels': ob._map_pixels(), 'smoothness': ob.background_map['smoothness']}
    inside  = valid > 0
    slope   = torch.linspace(-8.0, 12.0, N_λ, device=device).view(-1, 1, 1)
    plane   = bg_true.view(-1, 1, 1) + slope * (xx / W - 0.5) - 0.5 * slope * (yy / H - 0.5)
    sources = clean - bg_true.view(-1, 1, 1)
    solved  = lambda out: out[2].view(-1, 1, 1) + ob._render_map(out[3]) # the map: its level and the structure of its nodes

    for solver_ in ('linear', 'nonlinear'):
        out = ob.disentangle_flux(srcs, PSFs, sources + plane, solver=solver_, pixel_weights=valid, bg_map=bg_map)
        off = float((solved(out) - plane)[:, inside].abs().max())
        level_off = float((out[2] - torch.stack([plane[i][inside].median() for i in range(N_λ)])).abs().max())
        check(f"background map, {solver_} solver: a tilted background and the fluxes of a synthetic field",
              off < 5e-3 and rel(out[1], truth) < 1e-3 and level_off < 5e-3 and tuple(out[3].shape) == (N_λ, *ob._map_shape()),
              f"map within {off:.1e} over the valid field (a tilt of up to {float(slope.abs().max()):.0f} counts), its level within {level_off:.1e}, "
              f"fluxes rel. error {rel(out[1], truth):.1e}; {out[3].shape[-2]} x {out[3].shape[-1]} nodes")

    # With noise, as the nodes minimize absolute residuals: without it the pixels the map fits exactly take all the weight
    noisy  = clean + blob + torch.randn(N_λ, H, W, generator=g).to(data)
    mapped = ob.disentangle_flux(srcs, PSFs, noisy, solver='linear', pixel_weights=valid, bg_map=bg_map)
    const  = ob.disentangle_flux(srcs, PSFs, noisy, solver='linear', pixel_weights=valid, bg_mask=between)
    off_map, off_const = [float((background - bg_true.view(-1, 1, 1) - blob)[:, inside].abs().mean())
                          for background in (solved(mapped), const[2].view(-1, 1, 1).expand(N_λ, H, W))]
    flux_map, flux_const = [float(((out[1] - truth).abs() / truth).mean()) for out in (mapped, const)]
    check("background map: follows the light between the sources that a constant cannot, the fluxes are closer to the truth",
          off_map < 0.5 * off_const and flux_map < 0.5 * flux_const,
          f"mean |background error| {off_map:.2f} counts against {off_const:.2f} for the robust constant (a blob of 30 counts, noise of 1 count); "
          f"mean rel. flux error {flux_map:.1e} against {flux_const:.1e}")

    # In the OB: the map is what GetBackground returns, and data = sources + background + residual
    before = ob.background_method
    try:
        ob.background_method = 'accurate'
        field_map = ob.SimulateField(force_cpu=False)
        check("accurate uses the map cache key", ob._background_solved['sparse'] == ob._background_key('map'))
        B = ob.GetBackground('sparse')
        closure = (ob.cube_sparse - field_map - B).cpu() - ob._residual(False)
        level   = torch.stack([B[i][inside].median() for i in range(N_λ)])
        level_off = float((level - ob.background_sparse).abs().max())
        ok_map  = tuple(B.shape) == (N_λ, H, W) and float(closure[:, inside.cpu()].abs().max()) < 1e-4 and level_off < 1e-3
        ob.SimulateField(force_cpu=False, background='simple')
        check("simple overrides accurate for this call", ob.background_method == 'accurate'
              and ob._background_solved['sparse'] == ob._background_key('median'))
        check("background map in the OB: GetBackground is the map (a constant again after 'median'), the residual closes on it",
              ok_map and tuple(ob.GetBackground('sparse').shape) == (N_λ, 1, 1) and ob._map_nodes('sparse') is None,
              f"map {tuple(B.shape)}, data - sources - background - residual within {float(closure[:, inside.cpu()].abs().max()):.1e}, "
              f"background_sparse = median of the map within {level_off:.1e}")
    finally:
        ob.background_method = before

    if cuda:
        _, peak = peak_memory(lambda: ob.disentangle_flux(srcs, PSFs, data, solver='nonlinear', flux_reg=1e-7), device)
        check("disentangling: memory far below the matrix of the field", peak - torch.cuda.memory_allocated(device) / GB < 0.5 * A_GB,
              f"+{peak - torch.cuda.memory_allocated(device) / GB:.3f} GB, the matrix: {A_GB:.3f} GB (float32)")
    # Noisy slices: the median of the light left between the sources moves towards its mean with the noise. With the residual of
    # the same field without noise as bg_reference, the constant is the noise-free one
    noise     = 20.0 * torch.randn(N_λ, H, W, generator=g).to(data)
    leftover  = (clean + blob - robust[0]) * (valid > 0)
    alone     = ob.disentangle_flux(srcs, PSFs, clean + blob + noise, solver='linear', pixel_weights=valid, bg_mask=between)
    tied      = ob.disentangle_flux(srcs, PSFs, clean + blob + noise, solver='linear', pixel_weights=valid, bg_mask=between, bg_reference=leftover)
    drift     = lambda out: (out[2] - robust[2])
    check("robust background of noisy slices: drifts up alone, stays at the noise-free one with the residual of the field as reference",
          float(drift(alone).min()) > 0 and abs(float(drift(tied).mean())) < 0.25 * float(drift(alone).mean()),
          f"off the noise-free constant by {float(drift(alone).mean()):+.2f} counts alone and by {float(drift(tied).mean()):+.2f} with the reference, "
          f"on average over the wavelengths (noise of 20 counts; one wavelength: within {float(drift(tied).abs().max()):.2f})")

    del PSFs, G, b, linear, nonlinear, reference

    # ---------------------------------------------------------------- disentangling of the full spectrum under a memory limit
    if cuda:
        ob.SimulateField(full_spectrum=True, λ_stride=27)
        spectra_ref, bg_ref = ob.sources.spectra_full_true.clone(), ob.background_full.clone()
        gc.collect(); torch.cuda.empty_cache()
        ob.memory_limit = torch.cuda.memory_allocated(device) / GB + 0.75
        try:
            _, peak = peak_memory(lambda: ob.SimulateField(full_spectrum=True, λ_stride=27), device)
            errors  = rel(ob.sources.spectra_full_true, spectra_ref), rel(ob.background_full, bg_ref)
            check(f"full-spectrum disentangling of {N} sources under a memory limit: same spectra and background, peak under the limit",
                  peak < ob.memory_limit and max(errors) < 1e-5, f"limit {ob.memory_limit:.2f} GB, peak {peak:.2f} GB, rel. differences "
                  f"{errors[0]:.1e}, {errors[1]:.1e}")
        finally:
            ob.memory_limit = None

        # The level of the full spectrum is tied to the sparse wavelengths: over the slices of a sparse bin it averages to the sparse one
        ob.SimulateField(force_cpu=False, background='median')
        ob.SimulateField(full_spectrum=True, λ_stride=27, background='simple')
        binned = torch.stack([ob.background_full[int(a):int(b)].mean() for a, b in ob.bins_sparse])
        gaps   = ob._residual(True)[[int(a) for a, _ in ob.bins_sparse]][:, ob._background_pixels().cpu()] # a slice of every bin
        noise  = 1.4826 * torch.nanmedian((gaps - torch.nanmedian(gaps, dim=1, keepdim=True).values).abs(), dim=1).values
        off    = (binned - ob.background_sparse.cpu()).abs() / noise
        check("background of the full spectrum: averaged over a sparse bin, the level of the sparse wavelength", float(off.max()) < 0.02, # 14 % without the tie
              f"within {float(off.max()):.2%} of the noise of a slice between the sources ({float(noise.min()):.0f}-{float(noise.max()):.0f} counts); "
              f"levels {', '.join(f'{v:+.2f}' for v in binned.tolist())} against {', '.join(f'{v:+.2f}' for v in ob.background_sparse.tolist())}")

        # The background map of the full spectrum: the one of the sparse wavelengths interpolated, plus a constant per slice. The
        # sparse field is solved with the map for it, without replacing what is stored for the sparse wavelengths
        kept = ob.background_sparse.clone(), ob.sources.spectra_sparse_true.clone()
        ob.SimulateField(full_spectrum=True, λ_stride=27, background='accurate')
        check("background map of the full spectrum: the products of the sparse wavelengths (solved with 'median') are left as they are",
              ob._map_nodes('sparse') is None and torch.equal(kept[0], ob.background_sparse) and torch.equal(kept[1], ob.sources.spectra_sparse_true))
        ob.SimulateField(force_cpu=False, background='map')
        ob.SimulateField(full_spectrum=True, λ_stride=27, background='map')
        nodes_sparse, λs = ob._map_nodes('sparse'), slice(ob.N_wvl_full // 2, ob.N_wvl_full // 2 + 3)
        B = ob.GetBackground('full', λs)
        k = int(np.argmin(np.abs(np.asarray(ob.λ_full, dtype=float).ravel() - float(np.asarray(ob.λ_sparse, dtype=float).ravel()[3])))) # the slice of a sparse wavelength
        at_sparse = ob.GetBackground('full', [k]) - ob.background_full[k]
        expected  = ob._render_map(nodes_sparse[3:4]).cpu()
        valid_cpu = ob.valid_mask.squeeze().bool().cpu()
        closure   = (ob.cube_full[λs] - ob.simulated_full[λs] - B)[:, valid_cpu] - ob._residual(True)[λs][:, valid_cpu]
        check("background map of the full spectrum: the sparse map interpolated in wavelength over a constant per slice, the residual closes on it",
              nodes_sparse is not None and tuple(B.shape) == (3, H, W) and float((at_sparse - expected).abs().max()) < 0.02 * float(expected.abs().max()) + 1e-4
              and float(torch.nan_to_num(closure).abs().max()) < 1e-3,
              f"structure at {float(np.asarray(ob.λ_full, dtype=float).ravel()[k]):.0f} nm within {float((at_sparse - expected).abs().max()):.1e} of the sparse one "
              f"(up to {float(expected.abs().max()):.2f} counts), closure within {float(torch.nan_to_num(closure).abs().max()):.1e}")
        ob.SimulateField(force_cpu=False, background='median')

    # ---------------------------------------------------------------- SetWavelengths
    λ = model.λ_sim
    model.SetWavelengths(λ[:3])
    model.SetWavelengths(λ)
    check("SetWavelengths: a view of the current wavelengths is not taken for them", model.λ_sim.shape == λ.shape and tuple(model.model.wvl.shape)[-1] == len(λ))

    finish()


if __name__ == '__main__':
    main()
