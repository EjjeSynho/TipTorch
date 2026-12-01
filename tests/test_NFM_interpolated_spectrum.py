"""
Interpolated full-spectrum simulation of the NFM wrapper (`PSFModelNFM.SimulateSpectralRangeInterpolated`) against the exact one
(`SimulateSpectralRange`, all 3681 MUSE NFM slices).

The interpolated simulation renders every λ_stride-th slice (3 -> 1227 slices, 9 -> 409, 27 -> 137) and interpolates the PSFs linearly
along the wavelength in between. Checked:
  - λ_stride = 1 is the exact simulation (identical tensors); the output has the layout and the wavelengths of the exact one;
  - the node slices are the simulated ones (identical to a node-only simulation with the same batches);
  - a spectral sub-range and the batched-sources path (sequential=False, output on the GPU) work;
  - the nodes are those of the whole spectrum: a sub-range (bounds off the nodes, the extrapolated ends, the 100-slice batches of a
    disentangling) is the corresponding part of the full-spectrum cube, up to the batching floor; a range with no more slices than
    nodes is simulated exactly;
  - the exact cube is a valid reference: smooth along λ (no second difference above DEFECT x its median) and independent of the
    wavelength batching (batches of 37 vs 100 slices). Before the TipTorch sampling fix (tests/test_TipTorch_sampling.py) it had ~1.5 %
    steps wherever the legacy crop size changed, ~5 % steps from the float32 refractive index, and up to 6 % differences between
    batchings, which dominated the interpolation error (median 0.18 / 0.7 / 2 % for the strides 3 / 9 / 27 instead of ~1e-6 to 1e-5);
  - accuracy per stride against the exact cube (per-slice relative L2 error, peak error, max pixel error relative to the peak): every
    interpolated slice must be closer to the exact one than the neighbouring exact slice is (the median slice-to-slice change).

Timing: exact, interpolated, and the node slices alone (the difference is the interpolation overhead). The GPU is often shared: run on
an idle one for meaningful times (medians of --repeats runs).

One synthetic source of the MUSE NFM configuration (parameter_files/muse_ltao.ini), LO NCPAs on, with chromatic inputs set by hand:
jitter 40 -> 21 mas, astrometry ramps of +-0.4 px (x) and +-0.2 px (y) over the spectrum, a flux slope, phase bump + low-order NCPAs.
Results: tests/runs/interpolated_spectrum/{results.json, errors_vs_wavelength.png}. ~1 min, ~2 GB of GPU memory at 64 px.
Run:  python tests/test_NFM_interpolated_spectrum.py [--device cuda:0] [--fov 64] [--strides 3 9 27] [--batch 100] [--repeats 5]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tiptorch._config import DATA_FOLDER
from tiptorch.managers.config_manager import ConfigManager
from tiptorch.PSF_models.NFM_wrapper import PSFModelNFM

OUTPUT   = Path(__file__).resolve().parent / 'runs' / 'interpolated_spectrum'
N_SPARSE = 5     # control wavelengths of the splines (the sparse grid the model is built on)
DEFECT   = 20    # a second difference of the exact cube along λ above DEFECT x its median is a step or a kink

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)


def build_model(fov, device):
    config = ConfigManager().Load(DATA_FOLDER / 'parameter_files' / 'muse_ltao.ini')
    config['sources_science']['Wavelength'] = np.linspace(475e-9, 935e-9, N_SPARSE).tolist()
    config['sensor_science']['FieldOfView'] = int(fov)
    model = PSFModelNFM([config], multiple_obs=False, LO_NCPAs=True, N_spline_nodes=N_SPARSE, device=device)
    # Chromatic inputs of a plausible fit, so that the PSF changes along the spectrum beyond the λ/D and r0 scalings
    model.inputs_manager['J_ctrl'][:]   = torch.tensor([40., 33., 28., 24., 21.], device=device)
    model.inputs_manager['dx_ctrl'][:]  = torch.linspace(-0.4, 0.4, N_SPARSE, device=device)
    model.inputs_manager['dy_ctrl'][:]  = torch.linspace(0.2, -0.2, N_SPARSE, device=device)
    model.inputs_manager['F_ctrl'][:]   = torch.linspace(0.9, 1.0, N_SPARSE, device=device)
    model.inputs_manager['LO_coefs'][:, :4] = torch.tensor([20., 30., -15., 10.], device=device) # phase bump, defocus, astigmatisms
    return model


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(fn, device, repeats):
    ''' One untimed warm-up call, then the median wall-clock time of `repeats` calls and the peak GPU memory [GB]; returns (t, GB, result) '''
    result = fn()
    times = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(repeats):
        del result
        synchronize(device)
        t0 = time.perf_counter()
        result = fn()
        synchronize(device)
        times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == 'cuda' else 0.0
    return float(np.median(times)), peak, result


def rel_L2(approx, exact):
    ''' Per-slice relative L2 difference of two cubes [N_λ, N, N] '''
    return ((approx - exact).flatten(1).norm(dim=1) / exact.flatten(1).norm(dim=1)).numpy()


def slice_errors(approx, exact):
    ''' Per-slice errors of a cube [N_λ, N, N] against the exact one: relative L2, peak error and max pixel error (both relative to the peak) '''
    peak = exact.amax(dim=(-2, -1))
    return {
        'rel_L2':  rel_L2(approx, exact),
        'peak':    ((approx.amax(dim=(-2, -1)) - peak).abs() / peak).numpy(),
        'max_pix': ((approx - exact).abs().amax(dim=(-2, -1)) / peak).numpy(),
    }


def summary(errors, mask=None):
    ''' Median and max of every per-slice error over the slices of `mask` (all by default); None for an empty selection '''
    if mask is not None and not mask.any():
        return None
    return {key: {'median': float(np.median(v if mask is None else v[mask])), 'max': float(np.max(v if mask is None else v[mask]))}
            for key, v in errors.items()}


def node_only_simulation(model, λ_stride, batch):
    ''' The node slices of SimulateSpectralRangeInterpolated simulated alone, with the same batches, stored on the CPU '''
    λ_range, global_indices = model._spectral_range_indices()
    nodes = model._interpolation_nodes(len(λ_range), λ_stride)
    out = torch.zeros((1, nodes.numel(), model.model.N_pix, model.model.N_pix))
    def store(src_sl, out_sl, PSFs):
        out[src_sl, out_sl] = PSFs.cpu()
    model._simulate_slices(global_indices[nodes.to(global_indices.device)], [0], max(batch, 2), True, False, store)
    return out, nodes


def windowed_max(values, window):
    ''' Max over consecutive windows of `window` slices (the per-slice interpolation error vanishes on every node) '''
    n = len(values) // window * window
    return values[:n].reshape(-1, window).max(axis=1), np.arange(n).reshape(-1, window).mean(axis=1)


def defects_between_slices(exact):
    '''
    steps[j] = True when the cube [N_λ, N, N] is not smooth between the slices j and j+1: its second difference along λ (relative
    L2) exceeds DEFECT x its median at j or j+1. A step between j and j+1 shows at both, a kink (a slope change) at one of them.
    '''
    d2 = ((exact[2:] - 2 * exact[1:-1] + exact[:-2]).flatten(1).norm(dim=1) / exact[1:-1].flatten(1).norm(dim=1)).numpy()
    defect = np.concatenate([[False], d2 > DEFECT * np.median(d2), [False]]) # per slice, centred second differences
    return defect[:-1] | defect[1:]


def plot_errors(λ_nm, errors_by_label, exact_change, path, window=27):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ['#257de0', '#f47230', '#00b894'] # categorical slots 1-3 of the reference palette for the strides, grey for the references
    grey = '#8c8c8c'
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharex=True)

    ax = axes[0]
    strides_drawn = 0
    for label, errors in errors_by_label.items():
        env, centres = windowed_max(errors['rel_L2'], window)
        is_floor = label.startswith('exact')
        color = grey if is_floor else colors[strides_drawn] if strides_drawn < len(colors) else None
        strides_drawn += not is_floor
        ax.plot(np.interp(centres, np.arange(len(λ_nm)), λ_nm), env, lw=2, label=label, color=color, ls='--' if is_floor else '-')
    ax.set_yscale('log')
    ax.set_ylabel('Relative L2 error (max over windows)')
    ax.set_title(f'Interpolated vs exact cube, per slice (max over {window} slices)', fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc='lower left')

    ax = axes[1]
    ax.plot(0.5 * (λ_nm[1:] + λ_nm[:-1]), exact_change, lw=1, color=grey)
    ax.set_yscale('log')
    ax.set_ylabel('Relative L2 change to the next slice')
    ax.set_title('Exact cube: slice-to-slice change (smooth = no sampling steps)', fontsize=10)

    for ax in axes:
        ax.set_xlabel('Wavelength [nm]')
        ax.grid(alpha=0.25, lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--fov', type=int, default=64, help='PSF size [px] (64 = MUSEObservation default)')
    parser.add_argument('--strides', type=int, nargs='+', default=[3, 9, 27])
    parser.add_argument('--batch', type=int, default=100, help='simulated slices per forward pass (nodes for the interpolated runs)')
    parser.add_argument('--repeats', type=int, default=5, help='timed runs per configuration (after one warm-up run)')
    args = parser.parse_args()

    device = torch.device(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = build_model(args.fov, device)
    print(f'device {device}, {args.fov} px, batches of {args.batch} slices, strides {args.strides}', flush=True)

    # ── Exact reference, timed, and its validity ──────────────────────────────────────────────────────────────────────────────
    exact_kw = dict(λ_batch_size=args.batch, sequential=True, force_cpu=True)
    t_exact, mem_exact, (PSFs_exact, λ_exact) = timed(lambda: model.SimulateSpectralRange(**exact_kw), device, args.repeats)
    N_λ   = len(λ_exact)
    exact = PSFs_exact[0]
    λ_nm  = λ_exact.cpu().numpy() * 1e9
    print(f'exact: {N_λ} slices in {t_exact:.3f} s ({t_exact / N_λ * 1e3:.3f} ms per slice), peak GPU memory {mem_exact:.2f} GB', flush=True)

    change = rel_L2(exact[1:], exact[:-1]) # change of the exact PSF from every slice to the next
    steps  = defects_between_slices(exact)

    # Batching floor of the reference: the exact cube with other batch boundaries (37 slices per pass, coprime with the default batching)
    floor_batch = 37 if args.batch != 37 else 41
    PSFs_floor, _ = model.SimulateSpectralRange(λ_batch_size=floor_batch, sequential=True, force_cpu=True)
    floor_label = f'exact, batches of {floor_batch} vs {args.batch}'
    errors_by_label = {floor_label: slice_errors(PSFs_floor[0], exact)}
    del PSFs_floor
    floor_max = errors_by_label[floor_label]['rel_L2'].max()
    check('exact cube: smooth along λ (no step or kink between neighbouring slices)', steps.sum() == 0,
          f'slice-to-slice change median {np.median(change):.1e}, max {change.max():.1e}')
    check('exact cube: independent of the wavelength batching', floor_max < 1e-5, f'batches of {floor_batch} vs {args.batch}: max relative L2 {floor_max:.1e}')

    # ── Consistency checks ────────────────────────────────────────────────────────────────────────────────────────────────────
    PSFs_1, λ_1 = model.SimulateSpectralRangeInterpolated(λ_stride=1, **exact_kw)
    check('λ_stride = 1 is the exact simulation', torch.equal(PSFs_1, PSFs_exact) and torch.equal(λ_1, λ_exact))
    del PSFs_1

    λ_lo, λ_hi = 600e-9, 612e-9
    PSFs_sub_exact,  λ_sub_exact  = model.SimulateSpectralRange(λ_lo, λ_hi, λ_batch_size=args.batch)
    PSFs_sub_interp, λ_sub_interp = model.SimulateSpectralRangeInterpolated(λ_lo, λ_hi, λ_stride=3, λ_batch_size=args.batch)
    sub_err = rel_L2(PSFs_sub_interp[0], PSFs_sub_exact[0]).max()
    check('spectral sub-range: wavelengths and layout of the exact one, close to it',
          torch.equal(λ_sub_exact, λ_sub_interp) and PSFs_sub_exact.shape == PSFs_sub_interp.shape and sub_err < np.median(change),
          f'{len(λ_sub_exact)} slices, max relative L2 error {sub_err:.1e}')

    # A sub-range is the corresponding part of the full-spectrum cube: its nodes are those of the whole spectrum whatever its bounds
    # (bounds off the nodes, ranges within the extrapolated ends, between two nodes), and so are the batches of a disentangling
    for stride in (3, 9):
        PSFs_whole, _ = model.SimulateSpectralRangeInterpolated(λ_stride=stride, λ_batch_size=args.batch)
        comb = model._interpolation_nodes(N_λ, stride).tolist()
        i_lo = int((λ_exact < λ_lo).sum())
        ranges = {'600-612 nm': (i_lo, i_lo + len(λ_sub_exact) - 1), 'first 3 slices': (0, 2), 'last 3 slices': (N_λ - 3, N_λ - 1),
                  'bounds next to nodes': (comb[5] + 1, comb[7] - 1), 'between two nodes': (comb[5] + 1, comb[6] - 1)}
        errors = {}
        for label, (a, b) in ranges.items():
            PSFs_part, λ_part = model.SimulateSpectralRangeInterpolated(λ_exact[a].item(), λ_exact[b].item(), λ_stride=stride, λ_batch_size=args.batch)
            assert torch.equal(λ_part, λ_exact[a:b + 1]), label
            # A range with no more slices than nodes is simulated exactly (2 slices between two nodes for the stride 3)
            N_nodes = model._range_interpolation_nodes(torch.arange(a, b + 1), stride).numel()
            reference = exact if N_nodes >= b + 1 - a else PSFs_whole[0]
            errors[label] = rel_L2(PSFs_part[0], reference[a:b + 1]).max()
        batched = torch.cat([model.SimulateSpectralRangeInterpolated(λ_exact[a].item(), λ_exact[min(a + 100, N_λ) - 1].item(), λ_stride=stride,
                                                                     λ_batch_size=100, sequential=False)[0] for a in range(0, N_λ, 100)], dim=1)
        errors['batches of 100 slices'] = rel_L2(batched[0], PSFs_whole[0]).max()
        worst = max(errors, key=errors.get)
        # Range-relative nodes would differ by the interpolation error itself (up to 1.4e-5 for 9): the bound is 5x the batching floor
        check(f'λ_stride = {stride}: sub-ranges and wavelength batches are the slices of the full-spectrum cube', errors[worst] < 5 * max(floor_max, 1e-7),
              f'max relative L2 {errors[worst]:.1e} ({worst})')
        # A range with no more slices than nodes is simulated exactly
        a = comb[5] + 1
        PSFs_one, _ = model.SimulateSpectralRangeInterpolated(λ_exact[a].item(), λ_exact[a].item(), λ_stride=stride, λ_batch_size=args.batch)
        one_err = rel_L2(PSFs_one[0], exact[a:a + 1]).max()
        check(f'λ_stride = {stride}: a single slice off the nodes is simulated exactly', one_err < 5 * max(floor_max, 1e-7), f'relative L2 {one_err:.1e}')
        del PSFs_whole, batched

    PSFs_seq, _ = model.SimulateSpectralRangeInterpolated(λ_stride=9, λ_batch_size=args.batch, sequential=True,  force_cpu=False)
    PSFs_par, _ = model.SimulateSpectralRangeInterpolated(λ_stride=9, λ_batch_size=args.batch, sequential=False, force_cpu=False)
    par_err = ((PSFs_par - PSFs_seq).abs().max() / PSFs_seq.abs().max()).item()
    check('batched sources (sequential=False) and GPU output (force_cpu=False) match the sequential path', par_err < 1e-6, f'max difference / peak {par_err:.1e}')
    del PSFs_seq, PSFs_par

    # ── Interpolated runs: accuracy and timing per stride ─────────────────────────────────────────────────────────────────────
    record = {'device': str(device), 'fov': args.fov, 'batch': args.batch, 'N_slices': N_λ,
              'exact': {'time_s': t_exact, 'peak_GB': mem_exact, 'change_per_slice_median': float(np.median(change)),
                        'N_defects': int(steps.sum()), 'change_max': float(change.max())},
              'floor': {'batch': floor_batch, **summary(errors_by_label[floor_label])},
              'strides': {}}
    rows = []
    for stride in args.strides:
        interp_kw = dict(λ_stride=stride, **exact_kw)
        t_interp, mem_interp, (PSFs_interp, λ_interp) = timed(lambda: model.SimulateSpectralRangeInterpolated(**interp_kw), device, args.repeats)
        t_nodes, _, (PSFs_nodes, nodes) = timed(lambda: node_only_simulation(model, stride, args.batch), device, args.repeats)
        N_nodes = nodes.numel()

        check(f'λ_stride = {stride}: layout and wavelengths of the exact simulation', PSFs_interp.shape == PSFs_exact.shape and torch.equal(λ_interp, λ_exact))
        check(f'λ_stride = {stride}: the node slices are the simulated ones', torch.equal(PSFs_interp[:, nodes], PSFs_nodes))

        errors = slice_errors(PSFs_interp[0], exact)
        errors_by_label[f'λ_stride = {stride} ({N_nodes} slices simulated)'] = errors
        on_nodes = np.zeros(N_λ, dtype=bool)
        on_nodes[nodes.numpy()] = True
        outside = np.ones(N_λ, dtype=bool)
        outside[nodes[0]:nodes[-1] + 1] = False # extrapolated slices

        r = record['strides'][stride] = {
            'N_nodes': N_nodes, 'time_s': t_interp, 'nodes_only_s': t_nodes, 'peak_GB': mem_interp,
            'speed_up': t_exact / t_interp,
            'interpolation_us_per_slice': (t_interp - t_nodes) / (N_λ - N_nodes) * 1e6,
            'all': summary(errors), 'interpolated': summary(errors, ~on_nodes & ~outside), 'nodes': summary(errors, on_nodes),
            'extrapolated': summary(errors, outside),
        }
        rows.append(f"| {stride} | {N_nodes} | {t_interp:.3f} | {r['speed_up']:.1f}x | {t_nodes:.3f} | {r['interpolation_us_per_slice']:.1f} | "
                    f"{r['all']['rel_L2']['median']:.1e} | {r['all']['rel_L2']['max']:.1e} | {r['all']['peak']['max']:.1e} | "
                    f"{r['all']['max_pix']['max']:.1e} | {r['extrapolated']['rel_L2']['max'] if r['extrapolated'] else float('nan'):.1e} | "
                    f"{r['nodes']['rel_L2']['max']:.1e} |")
        print(f"λ_stride = {stride}: {N_nodes} nodes, {t_interp:.3f} s ({r['speed_up']:.1f}x), relative L2 error median "
              f"{r['all']['rel_L2']['median']:.1e} / max {r['all']['rel_L2']['max']:.1e}", flush=True)

        # Every slice closer to the exact one than the neighbouring exact slice (linear interpolation beats the nearest slice)
        check(f'λ_stride = {stride}: below the slice-to-slice change of the exact cube everywhere',
              r['all']['rel_L2']['max'] < np.median(change), f"{r['all']['rel_L2']['max']:.1e} < {np.median(change):.1e}")
        del PSFs_interp, PSFs_nodes

    # ── Report ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    floor = record['floor']
    print(f"\nexact: {t_exact:.3f} s for {N_λ} slices ({t_exact / N_λ * 1e3:.3f} ms per slice), peak GPU memory {mem_exact:.2f} GB; "
          f"slice-to-slice change median {np.median(change):.1e} and up to {change.max():.1e}")
    print(f"batching floor of the exact cube (batches of {floor_batch} vs {args.batch}): relative L2 median {floor['rel_L2']['median']:.1e} / max "
          f"{floor['rel_L2']['max']:.1e}, peak max {floor['peak']['max']:.1e}\n")
    print('| stride | simulated slices | time [s] | speed-up | nodes alone [s] | interpolation [µs/slice] | rel. L2 median | rel. L2 max | '
          'peak max | max pixel / peak | rel. L2 max, extrapolated ends | nodes: rel. L2 max |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    print('\n'.join(rows))

    (OUTPUT / 'results.json').write_text(json.dumps(record, indent=2))
    plot_errors(λ_nm, errors_by_label, change, OUTPUT / 'errors_vs_wavelength.png')
    print(f'\nresults: {OUTPUT / "results.json"}, {OUTPUT / "errors_vs_wavelength.png"}')

    print(f"\n{sum(results)}/{len(results)} checks passed")
    model.cleanup()
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
