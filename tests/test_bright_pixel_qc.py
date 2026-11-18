"""
Checks of the shared bright-pixel spectral QC functions in data_processing/MUSE_data_utils.py on synthetic cubes (CPU, a few seconds):

  - detect_flickering_peaks: recovers slices where the peak pixel of a bright source drops (charge overflow) and ignores a clean source;
  - spectral_outlier_scores: a single-slice spike at a pixel gets a high z-score / curvature and compact support;
  - peak_variability_excess: a flickering peak stands out in the binned sum/std representation of the STD-star cache;
  - detect_bad_voxels: the field-wide bad-voxel mask finds junk with an abnormal STAT variance, isolated spikes / dips and the depressed
    channels of flickering bright pixels, and leaves alone a bright star, narrow lines of sources, sky-line residuals and missing voxels;
  - repair_binned_slices: the bad voxels are removed from binned slices without touching the other pixels.

    python tests/test_bright_pixel_qc.py
"""
import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_processing.MUSE_data_utils import detect_flickering_peaks, spectral_outlier_scores, peak_variability_excess, NA_GAP_SLICES
from data_processing.MUSE_data_utils import detect_bad_voxels, repair_binned_slices

rng = np.random.default_rng(1)
N_wvl, H, W = 1500, 36, 36
yy, xx = np.mgrid[:H, :W]
psf = np.exp(-((yy - 18)**2 + (xx - 18)**2) / (2 * 1.2**2))
spectrum = 1.0 + 0.3 * np.sin(np.linspace(0, 6, N_wvl))

def make_roi(amp, noise=20.0):
    return amp * spectrum[:, None, None] * psf[None] + rng.normal(0, noise, (N_wvl, H, W))

results = []

# ---- detect_flickering_peaks: source 0 flickers (peak drops by 40 % in 25 slices), source 1 is clean
roi_bad, roi_ok = make_roi(6000.0), make_roi(6000.0)
bad = np.sort(rng.choice(np.arange(100, NA_GAP_SLICES[0] - 50), 25, replace=False))
roi_bad[bad, 18, 18] *= 0.6
ROIs = torch.tensor(np.stack([roi_bad, roi_ok]), dtype=torch.float32)
centers = torch.tensor([[18, 18], [18, 18]])
anomalous, overexposed, low_SNR, Na = detect_flickering_peaks(ROIs, centers)
recovered = int(anomalous[0, bad].sum())
false_bad = int(anomalous[0].sum()) - recovered
false_ok  = int(anomalous[1].sum())
# The adaptive quantile threshold always flags the upper tail of the ring/peak ratio, so a clean source gets ~1 % of its slices flagged
# (noise); the injected drops must be recovered well above that rate
results.append((recovered >= 10 and false_bad <= 15 and false_ok <= 30,
                f'detect_flickering_peaks: {recovered}/{len(bad)} injected slices flagged, {false_bad} extra on the flickering source, {false_ok} (noise) on the clean one'))
results.append((bool(Na[:, NA_GAP_SLICES[0]:NA_GAP_SLICES[1]].all()) and not bool(Na[:, :NA_GAP_SLICES[0]].any()), 'Na-gap mask covers exactly the gap'))

# ---- spectral_outlier_scores: a spike in one slice of the peak-pixel spectrum
spectra = torch.tensor(np.stack([roi_ok[:, 18, 18], roi_ok[:, 10, 10]]), dtype=torch.float32)
spectra[0, 700] += 3000.0
variance = torch.full_like(spectra, 20.0**2)
scores = spectral_outlier_scores(spectra, variance, half_window=11, exclude_radius=1)
z, c, s = scores['z_residual'], scores['z_curvature'], scores['support']
results.append((float(z[0, 700]) > 12 and float(c[0, 700]) > 8 and int(s[0, 700]) <= 2,
                f'spectral_outlier_scores: injected spike z={float(z[0, 700]):.0f}, curvature z={float(c[0, 700]):.0f}, support={int(s[0, 700])}'))
clean = z[1, scores['valid_range']]
results.append((float(clean.abs().nanmedian()) < 1.5 and float(clean.abs().max()) < 6,
                f'spectral_outlier_scores: clean pixel |z| median {float(clean.abs().nanmedian()):.2f}, max {float(clean.abs().max()):.1f}'))

# ---- peak_variability_excess on the binned representation of the two sources
edges = np.arange(0, N_wvl + 1, 100)
n_slices = np.diff(edges)
def binned(roi):
    cube = np.stack([roi[a:b].sum(0) for a, b in zip(edges[:-1], edges[1:])])
    std  = np.stack([roi[a:b].std(0) for a, b in zip(edges[:-1], edges[1:])])
    return cube, std
ex_bad = peak_variability_excess(*binned(roi_bad), n_slices)['excess']
ex_ok  = peak_variability_excess(*binned(roi_ok),  n_slices)['excess']
results.append((ex_bad.max() > 2.0 and ex_ok.max() < 1.6,
                f'peak_variability_excess: flickering source max excess {ex_bad.max():.1f}, clean source {ex_ok.max():.2f}'))

# ---- detect_bad_voxels: a field with a bright star, a faint source, missing voxels and injected artifacts
N_ch, S = 600, 40
gy, gx = np.mgrid[:S, :S]
gauss  = lambda cy, cx: np.exp(-((gy - cy)**2 + (gx - cx)**2) / (2 * 1.2**2))
smooth = 1.0 + 0.3 * np.sin(np.linspace(0, 6, N_ch))

star_spectrum = 6000.0 * smooth
star_spectrum[300:303] *= 0.5                                   # absorption line: all the pixels of the star scale together
truth = star_spectrum[:, None, None] * gauss(20, 20)[None] + 150.0 * smooth[:, None, None] * gauss(8, 30)[None]
truth[200] += 400.0 * gauss(8, 30)                              # narrow emission line of the faint source, PSF-shaped
truth[250] += 30.0                                              # sky-line residual: the same offset in the whole field

flickering = {}                                                 # (y, x) -> depressed channels of a bright pixel
for (y, x), (k0, k1), fraction in (((20, 20), (350, 450), 0.30), ((21, 20), (460, 560), 0.85)):
    flickering[(y, x)] = np.sort(rng.choice(np.arange(k0, k1), int(fraction * (k1 - k0)), replace=False))

signal = truth.copy()
for (y, x), channels in flickering.items():
    signal[channels, y, x] *= 0.4
sigma  = np.sqrt(5.0**2 + np.clip(signal, 0, None))             # sky + shot noise
noise  = rng.normal(0, 1, signal.shape)
cube_clean = truth + np.sqrt(5.0**2 + np.clip(truth, 0, None)) * noise
cube_bad   = signal + sigma * noise
stat       = 0.25 * 5.0**2 + np.clip(signal, 0, None)           # as in the MUSE cubes: STAT is right for the photon noise, 2x too low (in sigma) in the sky

artifacts = {'stat': [(50, 5, 5)], 'dip': [(120, 12, 30), (160, 33, 20), (160, 33, 21), (161, 33, 20), (161, 33, 21)], 'spike': [(140, 25, 6)]}
cube_bad[50, 5, 5], stat[50, 5, 5] = -15000.0, 2e8
cube_bad[120, 12, 30] -= 300.0
cube_bad[160:162, 33, 20:22] -= 250.0
cube_bad[140, 25, 6] += 300.0
stat[140, 25, 6] += 300.0

missing = np.zeros(signal.shape, dtype=bool)
missing[100:400, 30:34, 5:9] = True
missing[420, 15, 15] = True
for c in (cube_bad, cube_clean, stat):
    c[missing] = 0.0

cube_t, stat_t = torch.tensor(cube_bad, dtype=torch.float32), torch.tensor(stat, dtype=torch.float32)
table = detect_bad_voxels(cube_t, stat_t)
kinds = {(k, y, x): kind for k, y, x, kind in zip(table.wavelength_index, table.y, table.x, table.kind)}

for kind, voxels in artifacts.items():
    results.append((all(kinds.get(v) == kind for v in voxels), f"detect_bad_voxels: {len(voxels)} injected '{kind}' voxel(s) found: {[kinds.get(v) for v in voxels]}"))

on_star = (table.y - 20).abs().le(4) & (table.x - 20).abs().le(4)
results.append((not (on_star & (table.kind == 'stat')).any(), "detect_bad_voxels: the shot noise of the bright star is not flagged by the STAT stage"))

near_faint = (table.y - 8).abs().le(3) & (table.x - 30).abs().le(3)
kept = {
    'emission line of the faint source': int((near_faint & (table.wavelength_index == 200)).sum()),
    'field-wide offset':                 int((table.wavelength_index == 250).sum()),
    'absorption line of the star':       int((on_star & table.wavelength_index.between(300, 302)).sum()),
    'missing voxels':                    int(missing[table.wavelength_index, table.y, table.x].sum()),
}
results.append((sum(kept.values()) == 0, f"detect_bad_voxels: voxels flagged on {kept}"))

for (y, x), channels in flickering.items():
    at_pixel = table[(table.y == y) & (table.x == x) & (table.kind == 'flicker')].wavelength_index.to_numpy()
    recovered, extra = int(np.isin(channels, at_pixel).sum()), int((~np.isin(at_pixel, channels)).sum())
    results.append((recovered >= 0.9 * len(channels) and extra <= 2,
                    f'detect_bad_voxels: flickering pixel ({y}, {x}): {recovered}/{len(channels)} depressed channels flagged, {extra} good ones'))

injected = {v for voxels in artifacts.values() for v in voxels} | {(int(k), y, x) for (y, x), channels in flickering.items() for k in channels}
false_flags = [v for v in kinds if v not in injected]
results.append((len(false_flags) <= 5, f'detect_bad_voxels: {len(false_flags)} voxels flagged besides the {len(injected)} injected ones (of {cube_bad.size})'))

other_block = detect_bad_voxels(cube_t, stat_t, block_size=37)
results.append((table[['wavelength_index', 'y', 'x', 'kind']].equals(other_block[['wavelength_index', 'y', 'x', 'kind']]),
                'detect_bad_voxels: the result does not depend on the block size'))

# ---- repair_binned_slices: slices proportional to the bin sums, as in the cache of the MUSE cubes
edges   = np.stack([np.arange(0, N_ch, 100), np.arange(100, N_ch + 1, 100)], axis=1)
to_bins = lambda c: 0.01 * torch.tensor(np.stack([c[a:b].sum(0) for a, b in edges]), dtype=torch.float32)
binned_bad, binned_clean = to_bins(cube_bad), to_bins(cube_clean)
before  = binned_bad.clone()
summary = repair_binned_slices(binned_bad, cube_t, stat_t, table, edges)

touched = torch.zeros_like(binned_bad, dtype=torch.bool)
for k, y, x in zip(table.wavelength_index, table.y, table.x):
    touched[k // 100, y, x] = True
results.append((bool((binned_bad[~touched] == before[~touched]).all()) and summary['repaired'] == int(touched.sum()),
                f"repair_binned_slices: {summary['repaired']} pixels repaired, the other {int((~touched).sum())} are bit-identical"))

# Deviation from the slices of the artifact-free cube, relative on the star and absolute (binned units, noise ~0.5) on the sky
bright_pixel = binned_clean.abs() > 100
error_before, error_after = (before - binned_clean).abs(), (binned_bad - binned_clean).abs()
star_before, star_after = (float((err / binned_clean.abs())[touched & bright_pixel].max()) for err in (error_before, error_after))
sky_before,  sky_after  = (float(err[touched & ~bright_pixel].max()) for err in (error_before, error_after))
results.append((star_after < 0.02 and sky_after < 0.2 and star_before > 0.05 and sky_before > 2,
                f'repair_binned_slices: largest deviation from the clean slices, flickering star pixels {star_before:.1%} -> {star_after:.1%}, '
                f'sky pixels {sky_before:.1f} -> {sky_after:.2f}'))

for ok, msg in results:
    print(f'[{"PASS" if ok else "FAIL"}] {msg}')
print('[PASS] all checks passed' if all(ok for ok, _ in results) else '[FAIL] some checks failed')
