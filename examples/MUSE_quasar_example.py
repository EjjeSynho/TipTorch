#%% [markdown]
# # PSFs and spectra of the sources in a MUSE NFM observation
#
# The workflow of `MUSEObservation` on the quasar J0259-0901:
#
# 1. load the observation block (OB): reduced cube + one raw exposure. For better accuracy, they must be contemporaneous, but in practice any raw exposure of the OB will do;
# 2. define the sources: detect them or directly define them, name them, and add the ones the detection misses;
# 3. predict the PSF from the AO telemetry and atmospheric params, and fit it on the point sources if this prediction is not that accurate;
# 4. simulate the field over the sparse and only then over the full MUSE NFM spectrum. This simulation also disentangles the spectra from each other and from the background;
# 5. take the PSF and the spectrum of every source for the analysis, or export them to FITS.
#
# The class keeps its internal state in sync by itself: the sources are extracted and the PSF model is built on first use, and when
# the sources change after a fit, the model is rebuilt with the fitted PSF kept. Printing `ob` shows the state at any point.
#
# The PSF prediction comes from the installed NFM calibrator bundle (`~/.tiptorch` / WEIGHTS_FOLDER). You can use `ob.InitSimulation(path_to_bundle)` to change the used bundle (to be tested).
#%%
try:
    ipy = get_ipython()        # NameError if not running under IPython
    if ipy:
        ipy.run_line_magic('reload_ext', 'autoreload')
        ipy.run_line_magic('autoreload', '2')
except NameError:
    pass

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LogNorm

from tiptorch._config import default_device as device, project_settings
from tools.observations import MUSEObservation

#%% [markdown]
# ## 1. Load the observation
# The raw exposure provides the AO telemetry for the PSF prediction; with a cube combining several exposures, any raw exposure of the
# OB will do. The first load writes a cache of the OB metadata next to `cache_path` (it queries the ESO archive for the ambient
# conditions once); the next loads read it.

#%%
# data_folder = Path(project_settings["MUSE_data_folder"]) / 'quasars/J0259'
data_folder = Path(project_settings["MUSE_data_folder"]) / 'quasars/J0957'

# raw_path   = data_folder / "MUSE.2024-12-05T03_15_37.598.fits.fz"
# cube_path  = data_folder / "J0259-0901_all.fits"
# cache_path = data_folder / "J0259-0901_all.pickle"

raw_path   = data_folder / 'J0957-2242.645.fits.fz'
cube_path  = data_folder / 'J0957_804.fits'

# This one is created 
cache_path = data_folder / 'J0957.pickle'

ob = MUSEObservation(raw_path, cube_path, cache_path, device=device)
ob # target, conditions, cube, sources, PSF model and simulation state

#%% [markdown]
# ## 2. Sources
# A source is a position where the model renders a PSF. Every source has a stable integer **ID** (never renumbered, also after a
# deletion) and an optional unique **name**; every method takes either. `ob.sources_table` is the catalog, it can be edited directly.
#
# The **weight** column sets the role of a source: sources with a weight > 0 constrain the PSF fit, sources with weight 0 are simulated
# with the PSF extrapolated to their position. Use weight 0 (`fit=False` in `AddSources`) for anything that is not a point source.
#
# `DisplayField` and `DisplaySimulation` (all panels, zooms included) share one rendering, stored in `ob.display`: data minus background
# in log scale and false colours, with one intensity mapping per spectral regime computed from the data of the whole field, so colours and
# brightness can be compared between all the plots. E.g. `ob.display['sparse']['saturation'] = 1.5`, or `ob.display['scale'] = 'equalize'`
# for a histogram-equalized brightness. `zoom_in=True` shows only the region of the sources: their bounding box with a margin of half a
# PSF stamp (`PSF_size / 2`) plus `ob.display['zoom_pad']` pixels.

#%%
ob.DetectSources(nsigma=35, threshold='auto')
ob.NameSources({0: 'A', 1: 'B'}) # the two point sources of the quasar field
ob.DisplayField(zoom_in=True) # zoom_in: only the region of the sources
ob.sources_table

#%% [markdown]
# Other ways to edit the catalog, all followed automatically by the simulation:
# ```python
# ob.AddSources([[x, y]], names='C', fit=False)  # a source the detection missed; fit=False: simulated, not fitted
# ob.DeleteSources('B')                          # by name or ID, a list of them works too
# ob.sources_table.loc[1, 'weight'] = 0          # keep B in the simulation but out of the fit
# ob.sources_table = my_catalog                  # a catalog from a dedicated tool: x_peak, y_peak (+ optional name, weight, ID)
# ```
# Coordinates are pixels of the cube (0-based), like x_peak / y_peak.

#%% [markdown]
# ## 3. PSF prediction and fit
# `SimulateField()` renders all the sources and, by default, disentangles their spectra and a constant background per wavelength
# from the data. The first call builds the PSF model from the calibrator prediction. The sparse simulation (7 spectral bins) is fast and
# is what the fit uses.
#
# The NGS of J0259 is faint, J = 18.2 from the IRLOS flux, while the calibrator was trained on brighter stars (J < 15.5). The jitter of
# its photon noise, +27 mas here, is added to the predicted one (`ob` shows it); the fit starts closer to the jitter it finds (~32 mas)
# and reaches a lower loss. `MUSEObservation(..., faint_NGS_jitter=False)` switches it off.

#%%
ob.SimulateField()
ob.DisplaySimulation(plot_profiles=True, zoom_in=True)  # data minus background, model, residual; the radial profiles below

#%% [markdown]
# The fit refines the prediction on the sources with weight > 0:
# - `'PSF'`: the parameters of the PSF shape,
# - `'astrometry'`: sub-pixel shifts of every source (always recommended),
# - `'photometry'`: the flux normalization of every source.
#
# `repeat=2, max_iter=100` is usually enough. The fit clears the simulated fields, so simulate again afterwards.
#
# With uniform weights, the model halo dips under the data inside the AO control radius r_c = λ / (2 DM pitch) (9 px at 485 nm, 17 px at
# 928 nm) and rises over it just outside, at the control-radius ring. Two weightings of the fit remove most of it:
# - `AO_weight=4`: the AO-corrected region of the fitted sources (0.25-1 r_c) counts 4 times more than the rest of the field;
# - `λ_weights={928: 0}`: the reddest sparse bin (921-935 nm) is left out. It carries a wide halo the model does not have (instrumental,
#   still ~1 flux unit above the sky at 45-60 px from the sources, absent at 860 nm), which pulls the whole fit.
#
# On J0259, model / data of A at 0.5-1 r_c goes from 0.85-0.89 to 0.93, and at 1-1.5 r_c from 1.22 to 1.09, the cores within 2 %.
# `loss_weights` re-weights the terms of the loss (see the `FitPSFModel` docstring).

#%%
ob.FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100, AO_weight=4, λ_weights={928: 0})
ob.SimulateField()
ob.DisplaySimulation(plot_profiles=True, zoom_in=True)
ob

#%% [markdown]
# The residual shows an extended red object about 28 px above A, which the detection missed. It is not a point source, so it is added
# with `fit=False`: it is simulated with the PSF extrapolated to its position (its spectrum is then disentangled as for a point source),
# while the fit stays on A and B.
#
# Changing the sources after the fit does not lose it: the model is rebuilt on next use with the fitted PSF, the sources that are still
# there keep their astrometry and photometry, and new ones start from the prediction.

#%%
ob.AddSources([[179, 190]], names='C', fit=False)
ob # "the sources changed: the model is rebuilt on next use, keeping the fitted PSF"

#%%
ob.SimulateField() # rebuilds the model: prints what was kept
ob.DisplaySimulation(plot_profiles=False, zoom_in=True)

#%% [markdown]
# ## 4. Full spectrum
# The full-spectrum simulation (all 3681 slices) uses the fitted model and disentangles the spectra slice by slice. It is the one to use
# for the science products.
#
# `ob.λ_stride = N` (or `λ_stride=N` in a call) simulates the PSF in one slice out of N and interpolates the slices in between, for every
# full-spectrum product (`SimulateField`, `GetPSFs`, `Export`). With N = 9 the full-spectrum PSFs are ~5x faster and the spectra change
# by ~1e-5 of their flux; the default 1 simulates every slice. The FITS headers record it as LSTRIDE.

#%%
ob.SimulateField(full_spectrum=True)
ob.DisplaySimulation(plot_profiles=True, full_spectrum=True, focus_on_src='A')
ob.PlotSourceSpectra(smooth_kernel=15)

#%% [markdown]
# ## 5. Products
# ### Spectra
# `GetSpectra` returns a pandas Series for one source and a DataFrame with one column per source ID otherwise, indexed by the wavelength
# in nm. `attrs` holds the flux unit and whether the spectra are disentangled. Disentangled spectra are total fluxes: the PSFs are
# normalized to unit flux over an infinite radius, the flux outside the PSF stamp estimated from the on-axis PSF. Before `SimulateField`
# has run, they are only PSF-core averages (with a warning).

#%%
spectra = ob.GetSpectra()
spectrum_A = ob.GetSpectra('A')
print(spectra.attrs['unit'], '| disentangled:', spectra.attrs['disentangled'])
spectra.head()

#%% [markdown]
# ### PSFs
# `GetPSFs` returns a `PSFCube` per source: `data` [N_λ, N_pix, N_pix], `wavelengths` [nm], `origin` (the cube pixel of `data[:, 0, 0]`)
# and a FITS `header` with the WCS of the stamp. A source PSF includes its fitted sub-pixel shift, so it is aligned with the data around
# the source. Normalizations: `'sum'` (unit sum per slice over the stamp, the default), `'peak'`, `'total'` (unit flux over an infinite
# radius: the stamp holds the fraction of the flux inside it), or `'flux'` (the source as rendered in the model, the `'total'` PSF times
# its spectrum). `at=(x, y)` gives the PSF at any position of the field instead of a source.

#%%
psf_A  = ob.GetPSFs('A')                    # full spectrum, unit sum per slice
psf_at = ob.GetPSFs(at=(60, 260))           # a corner of the field, ~2.6" from its centre: no source there
print(psf_A.data.shape, psf_A.origin, psf_A.header['SRCNAME'])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].imshow(psf_A.white, norm=LogNorm(vmin=psf_A.white.max() * 1e-4), origin='lower')
axes[0].set_title("PSF of A, white light")
axes[1].imshow(psf_at.white, norm=LogNorm(vmin=psf_at.white.max() * 1e-4), origin='lower')
axes[1].set_title("PSF at (60, 260)")
# Fraction of the flux in the brightest pixel along the spectrum: the core sharpens towards the red, and is softer far off-axis
axes[2].plot(psf_A.wavelengths, psf_A.data.max(axis=(-2, -1)), label='A')
axes[2].plot(psf_at.wavelengths, psf_at.data.max(axis=(-2, -1)), label='(60, 260)')
axes[2].set_xlabel('Wavelength [nm]')
axes[2].set_ylabel('Peak / total flux')
axes[2].legend()
axes[2].grid(alpha=0.3)
plt.tight_layout()
plt.show()

#%% [markdown]
# ### Export
# `Export` writes FITS files: the catalog and the spectra (`*_spectra.fits`), one PSF cube per source with the WCS of its stamp
# (`*_psfs.fits`), and with `model=True` the model field and the background (`*_model.fits`). The primary headers record the cube,
# the raw exposure, the calibrator bundle and what was fitted.

#%%
products = ob.Export(data_folder / 'TipTorch_products', spectral='full', normalize='sum')
products

#%% [markdown]
# ## Save and restore
# `SaveState` stores the sources, spectra, PSF model and fit history, but not the cubes: load the OB from the same files, then the state.

#%%
state_path = data_folder / 'TipTorch_products' / (cube_path.stem + '_state.pkl')
ob.SaveState(state_path)

#%%
ob = MUSEObservation(raw_path, cube_path, cache_path, device=device)
ob.LoadState(state_path, device=device)
ob
