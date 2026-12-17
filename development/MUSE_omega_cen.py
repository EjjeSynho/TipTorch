# %% ω Centauri · interactive MUSE NFM experiment
"""Run sections 1–5 in order. The remaining cells inspect the fitted observation."""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tiptorch.MUSE import MUSEObservation

from tiptorch._config import project_settings
from datasets.MUSE_STD_dataset.STD_dataset_utils import MatchRawWithCubes
from datasets.NFM_globular_clusters.HST_catalog import load_sources
from tools.multisources import PlotSourcesProfiles, extract_ROIs

if 'get_ipython' in globals():
    get_ipython().run_line_magic('reload_ext', 'autoreload')
    get_ipython().run_line_magic('autoreload', '2')


def matched_stamps(data, model, sources, crop_size=7):
    """Keep the same catalog rows when edge cuts drop different stars in each cube."""
    data_rois, _, _, data_ids = extract_ROIs(data, sources, box_size=crop_size)
    model_rois, _, _, model_ids = extract_ROIs(model, sources, box_size=crop_size)
    positions, data_rows, model_rows = np.intersect1d(data_ids, model_ids, return_indices=True)
    return positions, torch.stack(data_rois)[data_rows], torch.stack(model_rois)[model_rows]


def peak_error(data, model):
    peak = np.nanmax(data, axis=(-2, -1))
    return 100 * np.abs(peak - np.nanmax(model, axis=(-2, -1))) / (peak + 1e-10)


# %% 1. Load the observation
data_folder = Path(project_settings['MUSE_data_folder']) / 'omega_cluster'
raw_folder = data_folder / 'raw_data'
cube_folder = data_folder / 'reduced_cubes'
metadata_folder = data_folder / 'metadata'
plots_folder = data_folder / 'plots'
plots_folder.mkdir(parents=True, exist_ok=True)

reduced_cube = 'DATACUBEFINALexpcombine_20200224T050448_7388e773.fits'
# reduced_cube = 'ADP.2019-05-30T08-10-58.821.fits'
# reduced_cube = 'ADP.2021-05-19T05-26-01.345.fits'
# reduced_cube = 'ADP.2021-05-19T05-26-01.337.fits'
# reduced_cube = 'ADP.2021-05-19T05-26-01.303.fits'
# reduced_cube = 'DATACUBEFINALscipost_20191102T010934_fb6f4016.fits'
# reduced_cube = 'DATACUBEFINALscipost_20220531T034028_d33feab3.fits'
# reduced_cube = 'ADP.2022-06-20T16-50-01.871.fits'

matches, _ = MatchRawWithCubes(raw_folder, cube_folder, verbose=False)
raw_path = raw_folder / matches.loc[matches['cube'] == reduced_cube, 'raw'].iloc[0]
cube_path = cube_folder / reduced_cube
cache_path = data_folder / 'cached_cubes' / f'{cube_path.stem}.pickle'

ob = MUSEObservation(
    raw_path, cube_path, cache_path,
    device=torch.device('cuda:1'),
    PSF_size=111,
    λ_stride=27,  # Simulate one PSF in 27 and interpolate. Set to 1 for every slice.
    # memory_limit=40,  # [GB] cap on the GPU memory of the fits and simulations: same results, in smaller batches. None uses what is free.
)
# Use 'accurate' for a spatial map or 'simple' for one sky level per wavelength.
# ob.background_method = 'simple'
ob.background_method = 'accurate'
ob


# %% 2. Load the HST catalog and inspect the field
# Every HST star with a position on the valid field (stars closer than a pixel are merged). The catalog also holds the stars just
# outside the field: outside='simulate' adds them, but their fluxes are not constrained yet. See datasets/NFM_globular_clusters/HST_catalog.py.
catalog_path = metadata_folder / f'HST_srcs_{cube_path.stem}.csv'
hst_catalog = pd.read_csv(catalog_path).set_index('ID')  # photometry for the diagnostics, NaN where HST has no measurement
sources = load_sources(catalog_path, ob.field_center, ob.valid_mask)

# sources = sources.nlargest(200, 'peak_value')
ob.sources_table = sources
# Loading estimates the floor automatically. To experiment, change it before prediction.
# ob.EstimateBackgroundFloor(fraction=1e-3, margin=30)
# ob.background_floor = [-8, -7, -5, -4.5, -4, -3.5, -5]
ob.DisplayField(filename=plots_folder / f'{cube_path.stem}_field.pdf')
ob.sources_table


# %% 3. Predict the PSF and solve the sparse spectra and background
ob.FitPSFModel(fit=['astrometry'], verbose=True)

field_predicted = ob.SimulateField()
ob.DisplaySimulation(filename=plots_folder / f'{cube_path.stem}_predicted_sparse.pdf')


# Use the prediction's background before the PSF fit replaces it.
pred_positions, observed, predicted = matched_stamps(
    (ob.cube_sparse - ob.GetBackground('sparse')).cpu(), field_predicted, ob.sources.table,
)
peak_values = ob.sources.table.iloc[pred_positions]['peak_value'].to_numpy(dtype=float)
pred_errors = peak_error(observed.nanmean(dim=1).numpy(), predicted.nanmean(dim=1).numpy())


# %% Diagnostics · white-light prediction error versus source brightness
valid = np.isfinite(peak_values) & (peak_values > 0) & np.isfinite(pred_errors) & (pred_errors >= 0)
fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
ax.scatter(peak_values[valid], pred_errors[valid], s=18, alpha=0.55, linewidths=0)
ax.set(xscale='log', xlabel='Source peak value [a.u.]',
       ylabel='Absolute peak prediction error [%]', title='White-light PSF prediction')
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)
fig.savefig(plots_folder / f'{cube_path.stem}_predicted_peak_error.pdf')
plt.show()


# %% 4. Fit the prediction and render the fitted sparse field
# Overlapping stellar halos benefit from a weaker penalty on excess model light and a stronger log term.
ob.FitPSFModel(
    fit=['PSF', 'astrometry', 'photometry'],
    repeat=3,
    max_iter=200,
    loss_weights={'positive': 0.2, 'log': 5e5},
    verbose=True,
)
field_sparse = ob.SimulateField(force_cpu=False)
ob.DisplaySimulation(filename=plots_folder / f'{cube_path.stem}_fitted_sparse.pdf')

# %% 5. Render the full spectrum with the fitted PSF
if ob.device.type == 'cuda':
    torch.cuda.synchronize(ob.device)
    
start = time.perf_counter()

field_full = ob.SimulateField(full_spectrum=True, N_λ_per_batch=100)

if ob.device.type == 'cuda':
    torch.cuda.synchronize(ob.device)
    
print(f'Full-spectrum simulation took {time.perf_counter() - start:.3f} s')

ob.DisplaySimulation(full_spectrum=True, filename=plots_folder / f'{cube_path.stem}_fitted_full.pdf')

# %% Spectra and optional state for the next session
spectra_sparse = ob.GetSpectra(spectral='sparse')
spectra_full   = ob.GetSpectra(spectral='full')
spectra_full.head()

# ob.SaveState()
# ob.LoadState()  # Restore in a new session after loading the same cube.

# %% Diagnostics · background at all three stages
# Compare the full solution with the sparse solution over the same wavelength bins.
bg_cube = ob.GetBackground('sparse')
bg_table = pd.DataFrame({
    'floor': ob.background_floor.cpu().numpy(),
    'background': ob.background_sparse.cpu().numpy(),
    'background - floor': (ob.background_sparse - ob.background_floor).cpu().numpy(),
    'background (full, bin average)': [ob.background_full[a:b].mean().item() for a, b in ob.bins_sparse],
}, index=pd.Index(np.round(np.asarray(ob.λ_sparse).ravel()).astype(int), name='λ [nm]'))

if bg_cube.shape[-1] > 1:
    in_field = bg_cube[:, ob.valid_mask.squeeze() > 0]
    for percentile in (2, 98):
        bg_table[f'map, {percentile} %'] = torch.quantile(in_field, percentile / 100, dim=-1).cpu().numpy()
        
print(bg_table.T.round(2).to_string())


# %% Diagnostics · MUSE / HST flux by brightness quintile
# A ratio below unity at the faint end can indicate oversubtraction even when the peak errors are small.
hst = hst_catalog.loc[ob.sources_table.loc[spectra_sparse.columns, 'HST ID']].copy()
hst.index = spectra_sparse.columns  # Use the same source IDs for all three spectra tables.

rows = {}
for band, pivot in {'F606W': 592., 'F625W': 631., 'F814W': 806.}.items():
    if band not in hst:
        continue
    muse_flux = np.array([np.interp(pivot, spectra_sparse.index, spectra_sparse[ID]) for ID in spectra_sparse])
    hst_flux = hst[band].to_numpy(dtype=float)
    measured = np.isfinite(hst_flux)  # stars without a measurement in this band
    muse_flux, hst_flux = muse_flux[measured], hst_flux[measured]
    quintiles = np.array_split(np.argsort(-hst_flux), 5)
    ratios = np.array([np.median(muse_flux[q] / hst_flux[q]) for q in quintiles])
    rows[f'{band} ({pivot:.0f} nm)'] = [*ratios / ratios[0], 100 * np.mean(muse_flux <= 0)]

print('Median MUSE / HST flux relative to the brightest quintile')
columns = ['brightest', '2nd', '3rd', '4th', 'faintest', 'sources without flux [%]']
print(pd.DataFrame.from_dict(rows, orient='index', columns=columns).round(2).to_string())


# %% Diagnostics · sparse radial profiles and Strehl ratio
data_sparse = ob.cube_sparse - bg_cube
PlotSourcesProfiles(
    data_sparse, field_sparse, ob.sources.table, radius=16, show=False,
    title='Fitted profiles (spectrally binned)', y_max=350, y_min=0.25,
)
plt.savefig(plots_folder / f'{cube_path.stem}_profile_fitted_{ob.model_type}.pdf', dpi=300)
plt.show()

ob.PlotStrehlRatio()


# %% Diagnostics · 7 × 7 PSF stamps, stacked over sources and averaged over wavelength
from tiptorch.tools.utils import FitMoffat2D_astropy

positions, data_stamps, model_stamps = matched_stamps(data_sparse, field_sparse, ob.sources.table)
flux = ob.sources.table.iloc[positions]['peak_value'].to_numpy(dtype=float)
data_stack = data_stamps.nanmean(dim=0).cpu().numpy()
model_stack = model_stamps.nanmean(dim=0).cpu().numpy()
data_white = data_stamps.nanmean(dim=1).cpu().numpy()
model_white = model_stamps.nanmean(dim=1).cpu().numpy()


def FWHM_error(data, model):
    """Absolute relative difference of the two Moffat widths in percent."""
    try:
        dx, dy, _, _ = FitMoffat2D_astropy(data)
        mx, my, _, _ = FitMoffat2D_astropy(model)
    except Exception:  # A single failed fit should not discard the other stars.
        return np.nan
    width = np.hypot(dx, dy)
    return 100 * abs(width - np.hypot(mx, my)) / width if width > 0 else np.nan


fwhm_by_wavelength = np.array([FWHM_error(d, m) for d, m in zip(data_stack, model_stack)])
peak_by_wavelength = peak_error(data_stack, model_stack)
print(f'Mean FWHM difference across wavelengths   {np.nanmean(fwhm_by_wavelength):.2f}%')
print(f'Mean peak difference across wavelengths   {np.nanmean(peak_by_wavelength):.2f}%')


# %% Diagnostics · white-light errors per star and text report
def error_summary(errors, flux):
    """Median and flux-weighted mean with the corresponding 16th and 84th percentiles."""
    valid = np.isfinite(errors)
    values = errors[valid]
    weights = np.maximum(flux[valid], 0)
    median = p16 = p84 = weighted_mean = wp16 = wp84 = np.nan
    if values.size:
        p16, median, p84 = np.percentile(values, [16, 50, 84])
    if weights.sum() > 0:
        weighted_mean = np.average(values, weights=weights)
        order = np.argsort(values)
        cumulative = np.cumsum(weights[order]) / weights.sum()
        wp16, wp84 = np.interp([0.16, 0.84], cumulative, values[order])
    return pd.DataFrame(
        [[median, p16, p84], [weighted_mean, wp16, wp84]],
        index=['Median', 'Flux-weighted mean'], columns=['Value [%]', '16th [%]', '84th [%]'],
    )


fwhm_by_source = np.array([FWHM_error(d, m) for d, m in zip(data_white, model_white)])
peak_by_source = peak_error(data_white, model_white)
fwhm_stats = error_summary(fwhm_by_source, flux)
peak_stats = error_summary(peak_by_source, flux)

report = f"""Sample   {cube_path.stem}

Mean FWHM difference across wavelengths   {np.nanmean(fwhm_by_wavelength):.2f}%
Mean peak difference across wavelengths   {np.nanmean(peak_by_wavelength):.2f}%

FWHM relative error per source (white light)
{fwhm_stats.round(2).to_string()}

Peak relative error per source (white light)
{peak_stats.round(2).to_string()}
"""
print(report)
report_path = plots_folder / f'errors_{ob.model_type}_fitted_{cube_path.stem}.txt'
report_path.write_text(report, encoding='utf-8')
print(f'Report saved to {report_path}')


# %% Diagnostics · peak error versus HST flux
from scipy.stats import gaussian_kde

valid = (flux > 0) & (peak_by_source > 0) & np.isfinite(peak_by_source)
points = np.vstack([flux[valid], peak_by_source[valid]])
log_points = np.log10(points)
fig, ax = plt.subplots()
if log_points.shape[1] > 2 and np.linalg.matrix_rank(np.cov(log_points)) == 2:
    density = gaussian_kde(log_points)(log_points)
    scatter = ax.scatter(*points, c=density, s=20, alpha=0.7, cmap='viridis')
    fig.colorbar(scatter, ax=ax, label='Density')
else:
    ax.scatter(*points, s=20, alpha=0.7)
ax.set(xscale='log', yscale='log', xlabel='Normalized HST flux [a.u.]', ylabel='Peak difference [%]')
ax.grid()
plt.show()


# %% Optional peak error histogram
# fig, ax = plt.subplots()
# ax.hist(peak_by_source, bins=50, range=(0, 100))
# for (label, (value, low, high)), color in zip(peak_stats.iterrows(), ['red', 'blue']):
#     ax.axvline(value, color=color, linestyle='--', label=f'{label} {value:.2f}% [{low:.2f}, {high:.2f}]')
#     ax.axvspan(low, high, alpha=0.1, color=color)
# ax.set(xlim=(0, None), xlabel='Peak difference [%]', ylabel='Number of sources')
# ax.legend()
# ax.grid(alpha=0.3)
# plt.show()


# %% Diagnostics · inspect one random white-light stamp
i_src = np.random.randint(len(positions))
data_stamp, model_stamp = data_white[i_src], model_white[i_src]
vmax = max(np.nanmax(data_stamp), np.nanmax(model_stamp))
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, stamp, title in zip(axes, [data_stamp, model_stamp, np.abs(data_stamp - model_stamp)],
                            ['Data (white light)', 'Model (white light)', 'Absolute difference']):
    image = ax.imshow(stamp, origin='lower', cmap='inferno', vmin=0, vmax=vmax)
    ax.set_title(title)
fig.colorbar(image, ax=axes, shrink=0.7)
plt.show()


# %% Diagnostics · full and sparse MUSE spectra against HST photometry
# Empirical band corrections and the original normalization from sparse bin sums to averages.
hst_weights = {'F435W': 1.0, 'F606W': 1.0, 'F625W': 0.93, 'F658N': 0.82, 'F814W': 1.0}
bands = [band for band in hst_weights if band in hst]
λ_hst = np.array([float(band[1:-1]) for band in bands])
flux_norm = 2.35 / np.median(np.diff(ob.bins_sparse, axis=1))
spectra_hst = hst[bands].mul(pd.Series(hst_weights)[bands]) * flux_norm

# Use the original seven stars when available, or the first seven for a short catalog.
first = 130 if len(spectra_full.columns) >= 137 else 0
fig, ax = plt.subplots(figsize=(6, 4))
for ID, color in zip(spectra_full.columns[first:first + 7], plt.cm.tab10.colors):
    ax.plot(spectra_full.index, spectra_full[ID], linewidth=0.25, alpha=0.2, color=color)
    ax.scatter(spectra_sparse.index, spectra_sparse[ID], color=color, s=30, alpha=0.8)
    ax.plot(λ_hst, spectra_hst.loc[ID], linewidth=0.25, color=color)
ax.set(xlabel='Wavelength [nm]', ylabel=r'Flux [$10^{-20}\,\mathrm{erg}\,\mathrm{s}^{-1}\,\mathrm{cm}^{-2}\,Å^{-1}$]',
       title='MUSE spectra and HST photometry')
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()
