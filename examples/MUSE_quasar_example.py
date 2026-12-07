#%% [markdown]
# # PSFs and spectra of the sources in a MUSE NFM observation
#
# The workflow of `MUSEObservation` on a lensed quasar, J0957-2242 here; it applies the same way to any OB whose PSF can be fitted on
# point sources:
#
# 1. load the observation block (OB): reduced cube + one raw exposure. For better accuracy, they must be contemporaneous, but in practice any raw exposure of the OB will do;
# 2. define the sources: detect the point sources (or give their positions) and name them;
# 3. predict the PSF from the AO telemetry and atmospheric params, and fit it on the point sources if this prediction is not that accurate;
# 4. simulate the field over the sparse and only then over the full MUSE NFM spectrum. This simulation also disentangles the spectra from each other and from the background;
# 5. take the PSF and the spectrum of every source for the analysis, or export them to FITS.
#
# The class keeps its internal state in sync by itself: the sources are extracted and the PSF model is built on first use, and when
# the sources change after a fit, the model is rebuilt with the fitted PSF kept. Printing `ob` shows the state at any point.
#
# The PSF prediction comes from the installed NFM calibrator bundle (`~/.tiptorch` / WEIGHTS_FOLDER). You can use `ob.InitSimulation(path_to_bundle)` to change the used bundle (to be tested).
#%%
from pathlib import Path
from tiptorch.MUSE import MUSEObservation

#%% [markdown]
# ## 1. Load the observation
# The raw exposure provides the AO telemetry for the PSF prediction; with a cube combining several exposures, any raw exposure of the
# OB will do. The first load writes a cache of the OB metadata to `cache_path` (it queries the ESO archive for the ambient conditions
# once, so it needs internet); the next loads read it.
#
# The computations run on the device set in `~/.tiptorch/project_config.json` (`"cuda:0"` by default); `MUSEObservation(...,
# device='cpu')` overrides it.

#%%
# The files of the observation: set the folder and the file names
data_folder = Path('/path/to/J0957')
raw_path    = data_folder / 'J0957-2242.645.fits.fz' # one raw exposure of the OB: it carries the AO telemetry
cube_path   = data_folder / 'J0957_804.fits'         # the reduced cube
cache_path  = data_folder / 'J0957.pickle'           # the OB metadata cache: written on the first load, read afterwards

ob = MUSEObservation(raw_path, cube_path, cache_path)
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
#
# Here the sources are the point sources the detection finds (the images of the quasar), named A, B, ... by decreasing brightness.

#%%
ob.DetectSources(nsigma=35, threshold='auto')
ob.NameSources(dict(zip(ob.sources_table.index, 'ABCDEFGH'))) # the detection sorts the sources by decreasing brightness
ob.DisplayField(zoom_in=True) # zoom_in: only the region of the sources
ob.sources_table

#%% [markdown]
# Other ways to edit the catalog, all followed automatically by the simulation, also after a fit (the fitted PSF is kept):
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
# If the NGS is fainter than the stars the calibrator was trained on (J > 15.5 at 200 Hz, J > 17.8 at 500 Hz, from the IRLOS flux), the
# jitter of its photon noise is added to the predicted one; `ob` shows how much. `MUSEObservation(..., faint_NGS_jitter=False)` switches
# it off.

#%%
ob.SimulateField()
ob.DisplaySimulation(plot_profiles=True, zoom_in=True)  # data minus background, model, residual; the radial profiles below

#%% [markdown]
# The fit refines the prediction on the sources with weight > 0:
# - `'PSF'`: the parameters of the PSF shape,
# - `'astrometry'`: sub-pixel shifts of every source (always recommended),
# - `'photometry'`: the flux normalization of every source.
#
# `repeat=2, max_iter=100` is usually enough. The fit prints one summary line; `verbose=True` shows the loss at every iteration. The
# fit clears the simulated fields, so simulate again afterwards.
#
# With uniform weights, the model halo dips under the data inside the AO control radius r_c = λ / (2 DM pitch) (9 px at 485 nm, 17 px at
# 928 nm) and rises over it just outside, at the control-radius ring. Two weightings of the fit remove most of it:
# - `AO_weight=4`: the AO-corrected region of the fitted sources (0.25-1 r_c) counts 4 times more than the rest of the field;
# - `λ_weights={928: 0}`: the reddest sparse bin (921-935 nm) is left out. It carries a wide halo the model does not have (instrumental,
#   still ~1 flux unit above the sky at 45-60 px from the sources, absent at 860 nm), which pulls the whole fit.
#
# `loss_weights` re-weights the terms of the loss. The `FitPSFModel` docstring describes all of them, with their effect on the quasars
# they were tested on.

#%%
ob.FitPSFModel(fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=100, AO_weight=4, λ_weights={928: 0})
ob.SimulateField()
ob.DisplaySimulation(plot_profiles=True, zoom_in=True)
ob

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
psf_A  = ob.GetPSFs('A')            # the PSF of A over the full spectrum, unit sum per slice
psf_at = ob.GetPSFs(at=(60, 260))   # the PSF at any position of the field (pixels of the cube)

#%% [markdown]
# ### Export
# `Export` writes FITS files:
# - `*_spectra.fits`: the catalog and the spectra;
# - `*_psfs.fits`: one PSF cube per source (`PSF_<ID>`);
# - `*_sources.fits`: one cube per source (`SRC_<ID>`), the source as the model puts it in the field: its PSF times its spectrum;
# - `*_residual.fits`: the data minus the sources and the background (`RESIDUAL`, NaN outside the valid field and at the bad voxels),
#   and the background (`BACKGROUND`): data = Σ sources + background + residual.
#
# The PSF and source cubes are stamps at the place of their source: the pixel `[0, 0]` of a stamp is the pixel (`STAMPX0`, `STAMPY0`)
# of the cube, and its WCS gives the sky position and wavelength of every voxel. A source goes back into the field with
# `field[:, y0:y0+n, x0:x0+n] += SRC`. The cubes are compressed (FITS tile compression, read transparently by astropy, DS9, ...), with
# errors far below the noise: on this OB a source cube takes ~7 MB instead of 60 MB, the residual ~300 MB instead of 1.5 GB;
# `compress=False` writes them exactly. The primary headers record the cube, the raw exposure, the calibrator bundle and what was fitted.

#%%
products = ob.Export(data_folder / 'TipTorch_products', spectral='full', normalize='sum')
products

#%% [markdown]
# ## Save and restore
# `SaveState` keeps what reproduces these results in a later session: the settings of the OB, the sources with their spectra and the
# background, the PSF model with the calibrator prediction and the fit history. The data stay in their files. By default the state goes
# next to the cache (`J0957_state.pth` here), where `LoadState` finds it.

#%%
ob.SaveState()

#%% [markdown]
# Load the OB again, in this session or a later one (it tells that a saved state exists), and restore the state. The spectra, the
# background and the PSF model are the saved ones: `GetSpectra`, `GetPSFs` and `Export` give the same results as before saving.

#%%
ob = MUSEObservation(raw_path, cube_path, cache_path)
ob.LoadState()
ob
