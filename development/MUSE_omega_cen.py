#%%
%reload_ext autoreload
%autoreload 2

import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from tiptorch._config import WEIGHTS_FOLDER, project_settings
from tools.observations import MUSEObservation
from tools.multisources import PlotSourcesProfiles, extract_ROIs
from datasets.MUSE_STD_dataset.STD_dataset_utils import MatchRawWithCubes

data_folder = Path(project_settings["MUSE_data_folder"]) / "omega_cluster"

RAW_FOLDER   = data_folder / "raw_data"
CUBES_FOLDER = data_folder / "reduced_cubes"
CACHE_FOLDER = data_folder / "cached_cubes"

default_device = torch.device("cuda:0")

# 'predicted': the PSF model is the calibrator prediction, only the astrometry is fitted. 'fitted': the whole PSF model is fitted
mode = 'predicted'
# The loss weights of a full fit of a crowded field (the 'fitted' mode), the others keep their defaults
CROWDED_LOSS_WEIGHTS = {'positive': 0.2, 'log': 5e5}
# The background solved with the fluxes: 'median', one robust constant per wavelength; 'map', a smooth map (nodes every 30 px,
# ob.background_map) for the light the model of the sources does not have. On the test cubes the map halves the scatter of the
# fluxes of the faintest fifth of the stars against HST
background = 'map'
# Full-spectrum PSFs: 1 simulates every slice of the cube, N one slice in N (9: ~7x faster, PSFs within 1e-5)
λ_stride = 1

#%%
files_matches, _ = MatchRawWithCubes(RAW_FOLDER, CUBES_FOLDER, verbose=False)

reduced_cube = "DATACUBEFINALexpcombine_20200224T050448_7388e773.fits"
# reduced_cube = "ADP.2019-05-30T08-10-58.821.fits" # meh
# reduced_cube = "ADP.2021-05-19T05-26-01.345.fits" # meh
# reduced_cube = "ADP.2021-05-19T05-26-01.337.fits"
# reduced_cube = "ADP.2021-05-19T05-26-01.303.fits"

# reduced_cube = "DATACUBEFINALscipost_20191102T010934_fb6f4016.fits"
# reduced_cube = "DATACUBEFINALscipost_20220531T034028_d33feab3.fits" # One source is nuts
# reduced_cube = "ADP.2022-06-20T16-50-01.871.fits"

raw_file   = RAW_FOLDER   / files_matches.loc[files_matches['cube'] == reduced_cube]['raw'].values[0]
cube_path  = CUBES_FOLDER / reduced_cube
cache_path = CACHE_FOLDER / f"{cube_path.stem}.pickle"

#%%
ob = MUSEObservation(
    raw_file,
    cube_path,
    cache_path,
    PSF_size = 111,
    # model_type='Moffat', #'psfao', #'TipTorch',
    model_type='TipTorch',
    device=default_device,
    λ_stride=27,
)

#%%
from tiptorch.tools.utils import rad2arc

OBID1   = ob.primary_header.get('OBID1', ob.primary_header.get('HIERARCH ESO OBS ID'))
EXPTIME = ob.primary_header['EXPTIME'] / 60.0

print(f"Metadata for {reduced_cube}:\n")

seeing = lambda r0, lmbd: rad2arc*0.976*lmbd/r0 # [arcs]

seeings = np.array([seeing(ob.reduced_telemetry[e].item(), 500e-9) for e in ['r0Tot', 'R0'] if np.isfinite(ob.reduced_telemetry[e].item())]).mean()
seeings = (seeings + ob.reduced_telemetry['Seeing (header)'].item()) / 2.0

NGS_mag = np.array([ob.reduced_telemetry[e].item() for e in ['NGS mag (header)', 'NGS mag (from ph.)', 'NGS mag (from 2x2)']])
NGS_mag = NGS_mag[np.isfinite(NGS_mag)].mean()

col_w = max(len(e) for e in ['RA (science)', 'DEC (science)', 'Airmass'])

print(f"{'OB ID':<{col_w}}  {OBID1}")
print(f"{'Exposure time':<{col_w}}  {EXPTIME:.1f} min")

for e in ['RA (science)', 'DEC (science)', 'Airmass']:
    print(f"{e:<{col_w}}  {ob.reduced_telemetry[e].item():.4f}")

print(f"{'Tau0 (header)':<{col_w}}  {ob.reduced_telemetry['Tau0 (header)'].item()*1e3:1.1f}")
print(f"{'Seeing':<{col_w}}  {seeings:.2f} arcsec")
print(f"{'NGS mag':<{col_w}}  {NGS_mag:.2f}")

#%%
# The sources: the pre-processed HST catalog of the field, positions in [asec] from the field center
sources_df = pd.read_csv(data_folder / f'metadata/HST_srcs_{cube_path.stem}.csv').set_index('ID').dropna()

sources = sources_df[['x, [asec]', 'y, [asec]', 'flux (total, normalized)']].copy()
sources.columns = ['x_peak', 'y_peak', 'peak_value']
sources[['x_peak', 'y_peak']] = sources[['x_peak', 'y_peak']] * 1e3 / 25.0 + ob.field_center # [asec] -> [pix]
sources['weight'] = 1.0 # all the sources take part in the fit

# The OB needs integer source IDs: catalog labels such as 'R0012465' (d33feab3, fb6f4016) become the names of the sources
sources['HST ID'] = sources.index

if not pd.api.types.is_integer_dtype(sources.index):
    sources['name'] = sources.index.astype(str)
    sources.index   = pd.RangeIndex(len(sources), name='ID')

# Leave the first N brighest sources
# sources = sources.nlargest(200, 'peak_value')

ob.sources_table = sources

#%%
# Stage 1. Loading the cube estimates the sparse floor for the initial spectra, PSF fit and first display.
# ob.EstimateBackgroundFloor(fraction=1e-3, margin=30) # repeat with different settings if needed
# ob.background_floor = [-8, -7, -5, -4.5, -4, -3.5, -5] # or set by hand, one value per sparse wavelength

ob.DisplayField()

#%%
# The PSF model, kept between the sessions in a state of the OB. A state is reused if it is newer than the installed calibrator bundle
# (a 'predicted' model is its prediction); an older one is kept under a .stale name instead of being overwritten
state_file = data_folder / f"metadata/OB_state_{mode}_{ob.model_type}_{cube_path.stem}.pth"
calibrator_bundle = WEIGHTS_FOLDER / 'NFM_calibrator/NFM_calibrator_bundle.pth'

if state_file.exists() and state_file.stat().st_mtime < calibrator_bundle.stat().st_mtime:
    state_file.rename(state_file.with_suffix('.pth.stale'))
    print(f"{state_file.name} predates the installed calibrator: renamed to .stale, not loaded")

if state_file.exists():
    ob.LoadState(state_file, recompute=False) # the sources, the floor and the PSF model; the fluxes are solved below
else:
    ob.InitSimulation()
    if mode == 'fitted':
        # Crowded field: a weaker penalty on the model above the data and a stronger log term. The default penalty holds the halos
        # under the data wherever the stars overlap (5-14 % at 4-50 px on .303), and the faint stars absorb the light left there
        ob.FitPSFModel(repeat=3, max_iter=200, loss_weights=CROWDED_LOSS_WEIGHTS)
    else:
        ob.FitPSFModel(fit=['astrometry'], repeat=1, max_iter=200)
    ob.SaveState(state_file)

#%%
# Background, stage 2: the fluxes of the sources and the background are solved from the cube itself (not from the cube minus the
# floor: the result does not depend on the floor). 'median': the constant that leaves a zero median residual between the sources,
# i.e. what the model of the sources does not explain there. 'map': the same with a grid of nodes in place of the constant, see
# SimulateField. background_sparse is the level of the background (for a map: its median over the field) and the last row of the
# table what stage 1 left. In a crowded field every pixel holds star light, so the level depends on the halos of the PSF model and
# lies on either side of the floor: below it if they explain light in the darkest pixels too
field_disentangled = ob.SimulateField(full_spectrum=False, disentangle_spectra=True, force_cpu=False, background=background)

bg_floor = ob.background_floor
bg_table = pd.DataFrame(
    {'floor': bg_floor.cpu().numpy(), 'background': ob.background_sparse.cpu().numpy(), 'background - floor': (ob.background_sparse - bg_floor).cpu().numpy()},
    index=pd.Index(np.round(np.asarray(ob.λ_sparse).ravel()).astype(int), name='λ, [nm]')
)
bg_cube = ob.GetBackground('sparse') # [N_λ, 1, 1] for a constant, [N_λ, H, W] for a map
if bg_cube.shape[-1] > 1: # the range of the map over the valid field
    in_field = bg_cube[:, ob.valid_mask.squeeze() > 0]
    bg_table['map, 2 %'], bg_table['map, 98 %'] = (torch.quantile(in_field, q, dim=-1).cpu().numpy() for q in (0.02, 0.98))
print(bg_table.T.round(2).to_string())

# The model field carries no background: remove it from the data too, so that the profiles and the error metrics below compare like with like
data_img = ob.cube_sparse - bg_cube

#%%
# Check of the background against HST: the flux of a source must be proportional to its HST flux, whatever its brightness, and a
# background off by a fraction of a count bends this relation at the faint end (0.4 counts: 30-60 % for the faintest fifth of the
# stars). Median MUSE / HST flux per brightness quintile, relative to the brightest one: 1 everywhere for the right background,
# below 1 at the faint end if it is too high. The peak errors below do NOT tell: they are lowest for a background that is too high
spectra_sparse = ob.GetSpectra(spectral='sparse')                                  # [N_λ] x [N_src], total fluxes
HST = sources_df.loc[ob.sources_table.loc[spectra_sparse.columns, 'HST ID']]      # the HST catalog in the order of the sources

rows = {}
for band, λ_pivot in {'F606W': 592.0, 'F625W': 631.0, 'F814W': 806.0}.items():
    if band not in HST.columns:
        continue
    flux_MUSE = np.array([np.interp(λ_pivot, spectra_sparse.index, spectra_sparse[ID]) for ID in spectra_sparse.columns])
    flux_HST  = HST[band].to_numpy(dtype=float)
    quintiles = np.array_split(np.argsort(-flux_HST), 5) # from the brightest to the faintest
    ratio = np.array([np.median(flux_MUSE[q] / flux_HST[q]) for q in quintiles])
    rows[f'{band} ({λ_pivot:.0f} nm)'] = list(ratio / ratio[0]) + [100.0 * np.mean(flux_MUSE <= 0)]

print("Median MUSE / HST flux per HST brightness quintile, relative to the brightest:")
print(pd.DataFrame(rows, index=['brightest', '2nd', '3rd', '4th', 'faintest', 'sources without flux, [%]']).T.round(2).to_string())

#%%
ob.DisplaySimulation(plot_profiles=False)

PlotSourcesProfiles(data_img, field_disentangled, ob.sources.table, show=False, radius=16, title=f'{mode.capitalize()} profiles + astrometry correction (spectrally binned)', y_max=350, y_min=0.25)

#%%
prefix = mode # 'predicted' or 'fitted': names the plots and the error report below

plt.savefig(data_folder / f"plots/profile_{prefix}_{ob.model_type}_{cube_path.stem}.pdf", dpi=300)

#%%
ob.PlotStrehlRatio()

#%%

#%%
from tiptorch.tools.utils import  FitMoffat2D_astropy

crop_size = 7

ROIs_0, _, _, _ = extract_ROIs(data_img,           ob.sources.table, box_size=crop_size)
ROIs_1, _, _, _ = extract_ROIs(field_disentangled, ob.sources.table, box_size=crop_size)

# Spectrally average the PSFs
avg_white = ( lambda x: torch.stack(x).mean(dim=1) if isinstance(x[0], torch.Tensor) else np.mean(np.stack(x), axis=1) )

PSFs_0_white = avg_white(ROIs_0)
PSFs_1_white = avg_white(ROIs_1)

PSF_0_avg = torch.stack(ROIs_0).mean(dim=0).cpu().numpy()
PSF_1_avg = torch.stack(ROIs_1).mean(dim=0).cpu().numpy()


FWHM_λ = []

for i in range(ob.N_wvl):
    f0_x, f0_y, model_0, fit_0 = FitMoffat2D_astropy(PSF_0_avg[i])
    f1_x, f1_y, model_1, fit_1 = FitMoffat2D_astropy(PSF_1_avg[i])

    f0 = np.sqrt(f0_x**2 + f0_y**2)
    f1 = np.sqrt(f1_x**2 + f1_y**2)
    FWHM_λ.append( np.abs(f0-f1) / f0 )
    
FWHM_λ = np.array(FWHM_λ) * 100
mean_fwhm_λ = np.mean(FWHM_λ)

print(f'Mean FWHM difference: {mean_fwhm_λ:.1f}%')

# ---------------------------------------------------
peak_0 = torch.stack(ROIs_0).mean(dim=0).amax(dim=(-2,-1)).cpu()
peak_1 = torch.stack(ROIs_1).mean(dim=0).amax(dim=(-2,-1)).cpu()
d = (peak_0 - peak_1).abs() / (peak_0 + 1e-10) * 100.0
mean_peak_λ = np.mean(d.cpu().numpy())

print(f'Mean peak value difference: {mean_peak_λ:.1f}%')


#%
FWHM_ob = []

for i in range(len(ob.sources)):
    try:
        f0_x, f0_y, _, _ = FitMoffat2D_astropy(PSFs_0_white[i,...].cpu().numpy())
        f1_x, f1_y, _, _ = FitMoffat2D_astropy(PSFs_1_white[i,...].cpu().numpy())
        f0 = np.sqrt(f0_x**2 + f0_y**2)
        f1 = np.sqrt(f1_x**2 + f1_y**2)
        FWHM_ob.append(np.abs(f0 - f1) / f0 if f0 > 0 else np.nan)
    except Exception:
        FWHM_ob.append(np.nan)
    
FWHM_ob = np.array(FWHM_ob) * 100

# Median and flux-weighted stats for FWHM errors
fwhm_flux = np.asarray(ob.sources.table['peak_value'].values[:len(FWHM_ob)], dtype=float)
fwhm_weights = np.where(fwhm_flux > 0, fwhm_flux, 0.0)

fwhm_valid = ~np.isnan(FWHM_ob)
fwhm_median   = np.median(FWHM_ob[fwhm_valid])
fwhm_p16, fwhm_p84 = np.percentile(FWHM_ob[fwhm_valid], [16, 84])

fwhm_w_avg = np.average(FWHM_ob[fwhm_valid], weights=fwhm_weights[fwhm_valid]) \
    if fwhm_weights[fwhm_valid].sum() > 0 else np.nan
_si = np.argsort(FWHM_ob[fwhm_valid])
_ds, _ws = FWHM_ob[fwhm_valid][_si], fwhm_weights[fwhm_valid][_si]
_cw = np.cumsum(_ws) / (_ws.sum() + 1e-12)
fwhm_wp16 = float(np.interp(0.16, _cw, _ds))
fwhm_wp84 = float(np.interp(0.84, _cw, _ds))

col_w = 22
print(f"\n{'FWHM relative error summary (per source, white-light)':^{3*col_w}}")
print('-' * 3 * col_w)
print(f"{'Statistic':<{col_w}}{'Value [%]':>{col_w}}{'1-sigma interval [%]':>{col_w}}")
print('-' * 3 * col_w)
print(f"{'Median':<{col_w}}{fwhm_median:>{col_w}.2f}{f'[{fwhm_p16:.2f}, {fwhm_p84:.2f}]':>{col_w}}")
print(f"{'Flux-weighted mean':<{col_w}}{fwhm_w_avg:>{col_w}.2f}{f'[{fwhm_wp16:.2f}, {fwhm_wp84:.2f}]':>{col_w}}")
print('-' * 3 * col_w)

#%
cutoff_id = None

a = PSFs_0_white[:cutoff_id, ...].amax(dim=(-2,-1)).cpu()
b = PSFs_1_white[:cutoff_id, ...].amax(dim=(-2,-1)).cpu()

d = (a-b).abs() / (a + 1e-10)

flux = np.asarray(ob.sources.table['peak_value'].values[:cutoff_id], dtype=float)
d_np = d.cpu().numpy() * 100
flux_valid = flux[:len(d_np)]  # guard against length mismatch
weights = np.where(flux_valid > 0, flux_valid, 0.0)
weighted_avg = np.average(d_np, weights=weights) if weights.sum() > 0 else np.nan

p16, p84 = np.percentile(d_np, [16, 84])

# Weighted 1-sigma percentiles
sorted_idx = np.argsort(d_np)
d_sorted = d_np[sorted_idx]
w_sorted = weights[sorted_idx]
cum_w    = np.cumsum(w_sorted) / (w_sorted.sum() + 1e-12)
wp16 = float(np.interp(0.16, cum_w, d_sorted))
wp84 = float(np.interp(0.84, cum_w, d_sorted))
median_val = np.median(d_np)

# plt.hist(d_np, bins=50, range=(0, 100))

# Median line + 1-sigma band
# plt.axvline(median_val, color='red',    linestyle='--', label=f'Median: {median_val:.2f}% [{p16:.2f}, {p84:.2f}]')
# plt.axvspan(p16, p84, alpha=0.10, color='red')
# plt.axvline(weighted_avg, color='blue', linestyle='--', label=f'Flux-weighted mean: {weighted_avg:.2f}% [{wp16:.2f}, {wp84:.2f}]')
# plt.axvspan(wp16, wp84, alpha=0.10, color='blue')
# plt.legend()
# plt.grid(alpha=0.3)
# plt.xlim(0, None)
# plt.ylabel('Number of sources')
# plt.xlabel('Relative difference in peak values, [%]')
# plt.show()

# Summary table
col_w = 22
print(f"\n{'Peak-value relative error summary':^{3*col_w}}")
print('-' * 3 * col_w)
print(f"{'Statistic':<{col_w}}{'Value [%]':>{col_w}}{'1-sigma interval [%]':>{col_w}}")
print('-' * 3 * col_w)
print(f"{'Median':<{col_w}}{median_val:>{col_w}.2f}{f'[{p16:.2f}, {p84:.2f}]':>{col_w}}")
print(f"{'Flux-weighted mean':<{col_w}}{weighted_avg:>{col_w}.2f}{f'[{wp16:.2f}, {wp84:.2f}]':>{col_w}}")
print('-' * 3 * col_w)


# Write results to a text file
report_path = data_folder / f"plots/errors_{ob.model_type}_{prefix}_{cube_path.stem}.txt"
with open(report_path, 'w') as _f:
    _f.write(f"Sample: {cube_path.stem}\n\n")
    _f.write(f"Spectrally-averaged metrics (white-light stack)\n")
    _f.write('-' * 3 * col_w + '\n')
    _f.write(f"  Mean FWHM difference (across wavelengths):      {mean_fwhm_λ:.2f}%\n")
    _f.write(f"  Mean peak-value difference (across wavelengths): {mean_peak_λ:.2f}%\n")
    _f.write('-' * 3 * col_w + '\n\n')
    _f.write(f"{'FWHM relative error (per source, white-light)':^{3*col_w}}\n")
    _f.write('-' * 3 * col_w + '\n')
    _f.write(f"{'Statistic':<{col_w}}{'Value [%]':>{col_w}}{'1-sigma interval [%]':>{col_w}}\n")
    _f.write('-' * 3 * col_w + '\n')
    _f.write(f"{'Median':<{col_w}}{fwhm_median:>{col_w}.2f}{f'[{fwhm_p16:.2f}, {fwhm_p84:.2f}]':>{col_w}}\n")
    _f.write(f"{'Flux-weighted mean':<{col_w}}{fwhm_w_avg:>{col_w}.2f}{f'[{fwhm_wp16:.2f}, {fwhm_wp84:.2f}]':>{col_w}}\n")
    _f.write('-' * 3 * col_w + '\n\n')
    _f.write(f"{'Peak-value relative error':^{3*col_w}}\n")
    _f.write('-' * 3 * col_w + '\n')
    _f.write(f"{'Statistic':<{col_w}}{'Value [%]':>{col_w}}{'1-sigma interval [%]':>{col_w}}\n")
    _f.write('-' * 3 * col_w + '\n')
    _f.write(f"{'Median':<{col_w}}{median_val:>{col_w}.2f}{f'[{p16:.2f}, {p84:.2f}]':>{col_w}}\n")
    _f.write(f"{'Flux-weighted mean':<{col_w}}{weighted_avg:>{col_w}.2f}{f'[{wp16:.2f}, {wp84:.2f}]':>{col_w}}\n")
    _f.write('-' * 3 * col_w + '\n')
print(f"Report saved to: {report_path}")


#%%
from scipy.stats import gaussian_kde

flux = np.asarray(ob.sources.table['peak_value'].values, dtype=float)
d_pct = d.cpu().numpy() * 100
valid = (flux > 0) & (d_pct > 0)
xy = np.vstack([np.log10(flux[valid]), np.log10(d_pct[valid])])
z_valid = gaussian_kde(xy)(xy)
z = np.zeros(len(flux))
z[valid] = z_valid

plt.xlabel('Flux (normalized), [a.u.]')
plt.ylabel('Difference, [%]')
plt.yscale('log')
plt.xscale('log')
plt.grid()
plt.scatter(flux, d_pct, c=z, s=20, alpha=0.7, cmap='viridis')
plt.colorbar(label='Density')
plt.show()

#%%
i_src = np.random.randint(0, ob.N_src)

p0   = PSFs_0_white[i_src].cpu()
p1   = PSFs_1_white[i_src].cpu()
diff = np.abs(p0 - p1)

vmin = 0.0
vmax = max(p0.max(), p1.max()).item()

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
im0 = axes[0].imshow(p0,   origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
im1 = axes[1].imshow(p1,   origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
im2 = axes[2].imshow(diff, origin='lower', cmap='inferno', vmin=vmin, vmax=vmax)
axes[0].set_title('Data (white-light)')
axes[1].set_title('Model (white-light)')
axes[2].set_title('Difference')
fig.colorbar(im2, ax=axes, shrink=0.7)
plt.show()


#%%
# Stage 3. The full spectrum: the PSFs of every slice of the cube (or one in λ_stride), the spectra of the sources and the background per
# slice, solved as for the sparse wavelengths
import time

if torch.cuda.is_available(): torch.cuda.synchronize()
t_start = time.perf_counter()

simulated_full = ob.SimulateField(full_spectrum=True, N_λ_per_batch=100, background=background)

if torch.cuda.is_available(): torch.cuda.synchronize()  # wait for async GPU kernels before stopping the clock
print(f"SimulateField (full spectrum) runtime: {time.perf_counter() - t_start:.3f} s")

# The level of the background of the full spectrum averaged over the bins of the sparse wavelengths, to compare with the sparse one
bg_table['background (full, bin average)'] = [ob.background_full[start:end].mean().item() for start, end in ob.bins_sparse]
print(bg_table.T.round(2).to_string())

#%% Data, model and residual of the full spectrum as RGB images, with the radial profiles of the sources
ob.DisplaySimulation(full_spectrum=True, plot_profiles=True)

#%%
# Spectra of the sources against HST
spectra_full   = ob.GetSpectra(spectral='full')   # [N_λ] x [N_src]: total fluxes per slice of the cube
spectra_sparse = ob.GetSpectra(spectral='sparse')

HST_weights = {'F435W': 1.0, 'F606W': 1.0, 'F625W': 0.93, 'F658N': 0.82, 'F814W': 1.0} # empirical multipliers per band, times 2.35
# Sparse slices are bin sums renormalized to bin averages by Δλ_full / Δλ_sparse = 1 / (channels per bin)
flux_λ_norm = 1.0 / np.median(np.diff(ob.bins_sparse, axis=1))

HST_bands = [band for band in HST_weights if band in sources_df.columns] # some catalogs lack a band
λ_HST = np.array([float(band[1:-1]) for band in HST_bands]) # [nm]
spectra_HST = sources_df.loc[ob.sources_table.loc[spectra_full.columns, 'HST ID'], HST_bands].to_numpy() * np.array([HST_weights[band] for band in HST_bands]) * 2.35 * flux_λ_norm

plt.figure(figsize=(6, 4))
for i_src, color in zip(range(130, 137), plt.cm.tab10.colors):
    ID = spectra_full.columns[i_src]
    plt.plot(spectra_full.index, spectra_full[ID], linewidth=0.25, alpha=0.2, color=color)         # full MUSE spectrum
    plt.scatter(spectra_sparse.index, spectra_sparse[ID], color=color, marker='o', s=30, alpha=0.8) # sparse wavelengths
    plt.plot(λ_HST, spectra_HST[i_src], linewidth=0.25, alpha=1, color=color)                       # renormalized HST fluxes

plt.xlabel('Wavelength, [nm]')
plt.ylabel(r'Flux, [ $10^{-20} \frac{erg} {s \, \cdot \, cm^2 \, \cdot \, Å} ]$')
plt.title('Sources spectra preview')
plt.grid(alpha=0.3)
plt.tight_layout()
# plt.yscale('log')
# plt.ylim(1e2, None)
plt.show()
