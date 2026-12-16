#%%
import sys, os
import time
import hashlib
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiptorch._config import WEIGHTS_FOLDER, default_torch_type, default_device

import torch
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn.functional as F

from copy import deepcopy
from tqdm import tqdm
from typing import Optional
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, replace
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

from data_processing.MUSE_data_utils import GetSpectrum, LoadCachedDataMUSE, detect_flickering_peaks, spectral_outlier_scores, NA_GAP_SLICES
from data_processing.MUSE_data_utils import detect_bad_voxels, repair_binned_slices, spectral_bin_edges
from machine_learning.calibrators.NFM_calibrator import NFMCalibrator, load_NFM_calibrator
from fitting.PSF_optimizer import OptimizePSFModel
from tiptorch.PSF_models.NFM_wrapper import PSFModelNFM
from tiptorch.PSF_models.NFM_Moffat import MoffatPSFModelNFM
from tiptorch.tools.utils import mask_square, generate_random_colors, rad2mas, rad2arc
from tools.plotting import _cube_to_RGB_array, equalization_levels
from tools.multisources import (
    add_ROIs,
    AddSources,
    SourcesData,
    SourcesSubset,
    DetectSources,
    DisplaySpectralCube,
    ExtractSourceImages,
    ROI_from_valid_mask,
    PlotSourcesProfiles,
    extract_ROIs,
    add_ROIs
)
from tools.batched_rendering import BatchedField, available_memory, normal_equations, plan_spectral_batches


@dataclass
class FitWeights:
    subset:     SourcesSubset
    per_src:    torch.Tensor
    spectral:   torch.Tensor
    total:      torch.Tensor
    phase_bump: float # positivity of the phase bump (1.5e-4; 1e3 with suppress_bump_flag)
    LO:         float # L2 of the LO aberrations and positivity of the defocus (1e-7; 1e3 with suppress_LO_flag)
    MSE:        float = 900.0 # squared residuals: the core and the inner halo
    MAE:        float = 2.6   # absolute residuals
    log:        float = 500.0 # squared log-ratio: every pixel by its relative error, the outer halo
    positive:   float = 2.0   # model above the data (against over-subtraction); where the noise dominates it holds the model under the data
    unit_flux:  float = 0.2   # F close to 1
    pixel:      Optional[torch.Tensor] = None # [N_wvl, H, W] weights of the residuals of the MSE / MAE / log terms (AO_weight), None = uniform

# The weights FitPSFModel(loss_weights=...) can change
LOSS_WEIGHT_TERMS = ('MSE', 'MAE', 'log', 'positive', 'unit_flux', 'LO', 'phase_bump')

# Faint NGS (MUSEObservation(faint_NGS_jitter=True)). The calibrator is trained on STD stars; for an NGS fainter than the faintest of them
# at the same IRLOS frame rate, the photon noise of the tip-tilt sensing adds a jitter it does not predict. The predicted jitter gets, in
# quadrature, J_NGS = FAINT_NGS_JITTER_REF * sqrt(10**(0.4 (m - m_floor)) - 1): the photon-noise jitter (proportional to 1 / sqrt(flux))
# beyond what the calibrator learned at m_floor. m is the J magnitude from the IRLOS flux ('NGS mag (from ph.)', what the calibrator sees).
# m_floor per IRLOS frame rate [Hz]: at 200 Hz (the regime of faint NGS) the training set has 13 high-gain stars, none fainter than 15.8;
# at 500 Hz it reaches 17.8, and the calibrator predicts part of the rise of the jitter up to there. FAINT_NGS_JITTER_REF is fitted on the
# lensed quasars J0957, J0259 and J0144 (J = 17.2-18.4 at 200 Hz): the law gives their fitted jitter excess (15-29 mas) within 10 %.
FAINT_NGS_MAG_FLOOR  = {200: 15.5, 500: 17.8} # J magnitude from the IRLOS flux, per IRLOS frame rate
FAINT_NGS_MAG_FLOOR_OTHER = 15.5              # other or unknown frame rates
FAINT_NGS_JITTER_REF = 8.0                    # [mas]

# Rendering of the field plots (MUSEObservation.display): the scale, and per spectral regime the colour settings of DisplaySpectralCube.
# vmin is the floor of the 'log' / 'linear' scales; noise_sigma the noise floor of 'equalize' (see tools.plotting.equalization_levels).
# abs_per_slice for residuals: |values| summed over λ (the sparse look), or |sum over λ| for the full spectrum, where |noise| summed over 3681 slices
# would bury anything fainter than the noise of one slice (e.g. a lens galaxy in the residual).
# The MUSE range is mapped onto the visible one (false colours).
DISPLAY_DEFAULTS = {
    'scale':  'log', # 'log', 'linear' or 'equalize' (histogram equalization of the brightness above the sky noise)
    'zoom_pad': 8,   # [px] zoom_in: the margin around the sources is half a PSF stamp (PSF_size / 2) plus this
    'sparse': {'saturation': 1.25, 'contrast': 1.25, 'wb_shift': -0.2, 'mg_shift': 0.075, 'vmin': 0.1, 'noise_sigma': 3.0, 'abs_per_slice': True},
    'full':   {'saturation': 1.25, 'contrast': 1.25, 'wb_shift': -0.3, 'mg_shift': 0.15,  'vmin': 0.1, 'noise_sigma': 3.0, 'abs_per_slice': False},
}

# Compression of the cubes written by Export(compress=True): FITS tile compression, one tile per slice, RICE_1 with quantization and
# subtractive dithering (SUBTRACTIVE_DITHER_2: exact zeros and NaNs are kept; a fixed seed: the same data give the same file).
# Flux cubes (the sources, the model field): a fixed step of EXPORT_FLUX_STEP times the noise of the quiet slices of the cube (the 5th
# percentile over the slices of the median sqrt(STAT) of the valid field): the errors, at most half a step, stay ~100 times under the
# noise (on J0957, 1.3 % of the noise of the quietest voxels at most). 8x (source A) to 13x (D) smaller there; the model field, 94 %
# exact zeros, more. Residual and PSFs: 1/EXPORT_QUANTIZE_LEVEL of the noise estimated by CFITSIO
# per slice. The residual is 5x smaller with an rms error of 4 % of the noise; a PSF has no noise, its step falls to ~1e-7 of its peak
# (the precision of float32) and it is 3x smaller. Lossless compression (GZIP_2) gains only 1.3x on these float cubes, and is slow.
EXPORT_FLUX_STEP      = 0.01
EXPORT_QUANTIZE_LEVEL = 16.0


@dataclass
class PSFCube:
    """
    The PSF of one source or field position, as returned by MUSEObservation.GetPSFs().

    data[:, j, i] lies at the pixel (x0 + i, y0 + j) of the science cube (0-based), with (x0, y0) = origin. A source PSF includes the
    sub-pixel shift fitted by the astrometry, so it is aligned with the data around the source; a PSF at a field position is centred on
    the central pixel of the stamp.
    """
    data:        np.ndarray            # [N_λ, N_pix, N_pix]
    wavelengths: np.ndarray            # [N_λ], nm
    origin:      tuple                 # (x0, y0), science-cube pixel of data[:, 0, 0]
    ID:          Optional[int] = None  # None for a PSF at a field position
    name:        str = ''
    normalize:   Optional[str] = 'sum' # 'sum': unit sum per slice, 'peak': unit peak per slice, 'flux': the source in the model field, None: raw
    unit:        str = ''              # flux unit for normalize='flux', empty otherwise
    header:      Optional[fits.Header] = None # WCS of the stamp and provenance

    @property
    def white(self) -> np.ndarray:
        """ The PSF averaged over wavelength, [N_pix, N_pix]. """
        return self.data.mean(axis=0)

    def to_hdu(self) -> fits.ImageHDU:
        return fits.ImageHDU(self.data.astype(np.float32), header=self.header)

    def save(self, path, overwrite: bool = True) -> Path:
        """ Writes the PSF as a single-extension FITS file. """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList([fits.PrimaryHDU(), self.to_hdu()]).writeto(path, overwrite=overwrite)
        return path


class MUSEObservation:
    """ Class for simulating and fitting a MUSE NFM observation block (OB). """
    
    # Background settings. Defaults at the class level: an OB created before they existed (a kernel with autoreload) still finds them
    background_method = 'median'  # how SimulateField solves the background per wavelength: 'median', 'lsq' (constants) or 'map'
    background_mask   = {'min_radius': 2, 'max_radius': 22, 'border_margin': 30} # the pixels between the sources, see _between_sources_mask
    # The background map (background_method = 'map', see SimulateField): node spacing [px], weight of the curvature penalty, and the
    # pixels it is measured on (as background_mask; denser, a map needs pixels all over the field)
    background_map    = {'spacing': 30, 'smoothness': 0.01, 'min_radius': 2, 'max_radius': 10, 'border_margin': 5}
    _background_nodes = None      # {'sparse' | 'full': nodes of the background map of the regime, None = constant}, see GetBackground
    _background_solved = None     # {'sparse' | 'full': what the background of the regime was solved with}, see _background_key
    _background_floor = None      # see background_floor

    def __init__(
        self,
        raw_path:   None | str | Path = None,
        cube_path:  None | str | Path = None,
        cache_path: None | str | Path = None,
        PSF_size:   int = 64, 
        model_type: str = 'TipTorch',
        device: None | torch.device = default_device,
        bad_voxels: bool | dict = True,
        λ_stride:   int = 1,
        faint_NGS_jitter: bool = True,
        memory_limit: None | float = None,
    ):
        """
        memory_limit: [GB] cap on the memory this process uses on the device (the VRAM of the GPU, e.g. 4 or 8), for the simulation of
        the sparse field: the sources are simulated in batches that fit under it (tools/batched_rendering.py), in FitPSFModel with the
        same gradients as in one shot. None (default): what is free on the device when a method is called. Can be changed at any time
        (ob.memory_limit).

        bad_voxels: detect the bad voxels of the cube when it is loaded (detect_bad_voxels in data_processing/MUSE_data_utils.py: junk
        with an abnormal STAT variance, isolated spikes and dips, flickering bright pixels). They are removed from the sparse cube and get
        zero weight in mask_full; the full cube itself is not modified. A dict overrides the detector defaults (BAD_VOXEL_DEFAULTS),
        False switches the detection off.

        λ_stride: how the full-spectrum PSFs are computed (see the λ_stride property): 1 simulates every slice, N simulates one slice in N
        and interpolates the others.

        faint_NGS_jitter: for an NGS fainter than the calibrator's training stars at the same IRLOS frame rate (J > 15.5 at 200 Hz,
        > 17.8 at 500 Hz, from the IRLOS flux), add the jitter of its photon noise to the prediction (see FAINT_NGS_JITTER_REF). Applied
        when the model is built from the prediction; nothing changes for a brighter NGS.
        """
        
        self.raw_path   = raw_path
        self.cube_path  = cube_path
        self.cache_path = cache_path
        self.device     = device
        self.model_type = model_type.lower()
        self.suppress_bump_flag = False # Flag to suppress fitting of the "phase bump" NCPA of MUSE NFM
        self.suppress_LO_flag   = False # Flag to suppress fitting of the quasi-static LO aberrations
        # Helper function during the fitting
        self.force_positive_coef = lambda x: torch.clamp(-x, min=0).pow(2).mean()
        
        self.verbose = True
        # Initialize no sources in the OB yet. sources_table is the user-facing catalog: one row per source, indexed by a stable integer
        # ID (never renumbered), with an optional 'name'. sources (SourcesData) holds what is extracted from the cube for these sources;
        # it is rebuilt from the catalog whenever the catalog changes (see _ensure_sources)
        self._next_source_id = 0 # IDs are never reused within a catalog
        self.sources_table = None
        self.sources = None
        self.mask_full = None # full-cube QC mask (1 = good pixel), computed by ExtractSources / _compute_mask_full: bad voxels + bad source peaks
        self.N_src = 0
        # Sources too close to the edge of the valid field are dropped when their PSF box has more than this fraction of invalid pixels
        self.max_nan_fraction = 0.7

        # The number of λ slices simulated per batch for the full-spectrum simulation
        self.λ_batch_size = 100
        # One slice simulated per λ_stride slices of the full spectrum, the others interpolated (1 = every slice simulated)
        self.λ_stride = λ_stride
        self._λ_stride_spectra = None # the λ_stride of the PSFs the full spectra were last disentangled with (provenance)
        # Whether the '*_true' spectra come from disentangling with the current PSF model and sources ('sparse' / 'full' regime)
        self._disentangled = {'sparse': False, 'full': False}
        # How SimulateField solves the constant background per wavelength (see its 'background' argument): 'median' or 'lsq'
        self.background_method = 'median'
        # The pixels between the sources on which the 'median' background is measured (see _between_sources_mask), all in px
        self.background_mask = dict(type(self).background_mask)
        self.background_map  = dict(type(self).background_map)
        # [N_wvl] level subtracted from the sparse cube for the fit of the PSF model, None = nothing (see background_floor)
        self._background_floor = None
        self.bg_prior = None # [N_wvl] background of the sparse wavelengths set by hand: SimulateField() then solves the fluxes only
        # Jitter [mas] added in quadrature to the prediction for a faint NGS (see _apply_faint_NGS_jitter); 0 when none
        self.faint_NGS_jitter = faint_NGS_jitter
        self.NGS_jitter = 0.0
        # [GB] cap on the memory of the process on the device, None = what is free when a method is called (see BatchedField)
        self.memory_limit = memory_limit
        
        self.PSF_model = None
        self.hot_pixel_table = None
        # Bad voxels found in the whole cube when it is loaded: None if the detection is off
        self.bad_voxel_params = None if bad_voxels is False else (dict(bad_voxels) if isinstance(bad_voxels, dict) else {})
        self.bad_voxel_table  = None
        self._bright_regime   = None # voxels tested for flicker instead of isolated spikes, see _in_bright_regime()
        
        # Define the half-width of the region for spectrum extraction = ~size of the PSF core
        self.flux_core_radius = 2 # [pix]
        # Define how many pixels are averaged when extracting the spectra from the PSF core
        self.N_core_pixels = (self.flux_core_radius*2 + 1)**2  # [pix²], this expression assumes a square mask for the core flux estimation

        try:
            self._load_data()
            self.EstimateBackgroundFloor()
            
        except Exception as e:
            print(f"Error loading data: {e}")
            raise e
        
        # Simulated PSF size
        self.PSF_size = PSF_size
        self.model_config['sensor_science']['FieldOfView'] = self.PSF_size # Sice of the PSF to simulate
        
        # Empty image to store the simulated PSFs while adding them to the right locations in the field. This is more memory efficient than storing all PSFs
        # separately and also allows to overlap sources on top of each other, which is important for a realistic simulation and fitting
        self.canvas_sparse = torch.zeros([self.N_wvl, self.cube_sparse.shape[-2], self.cube_sparse.shape[-1]], device=self.device)

        # Region to plot when visualizing the sources and fitting results
        self.ROI_plot = ROI_from_valid_mask(self.valid_mask)["slice"]
        
        self.simulated_sparse = None # stores simulated field
        self.simulated_full   = None # stores simulated field for the full MUSE-NFM spectrum
        self.calibrator       = None # NFMCalibrator / NFMFactorCalibrator (load_NFM_calibrator) used to initialize / fine-tune the physical model
        self._calibrator_path = None
        # The sources (ID, x_peak, y_peak) the PSF model was built for: when they differ from the extracted sources, the model is rebuilt
        self._model_sources = None
        self.fit_history = [] # one entry per FitPSFModel() call since the model was built from the calibrator prediction
        # The inputs of the PSF model as InitSimulation() set them (the calibrator prediction), before any fit: {name: tensor}, on CPU
        self.PSF_prediction = None
        # The stamp fraction of the on-axis PSF at the spline nodes: normalizes the stamp PSFs to unit total flux (see _unit_flux_factor)
        self.stamp_fraction_ctrl = None

        if self.verbose and self.state_path is not None and self.state_path.is_file():
            print(f"A saved state of this OB exists: ob.LoadState() restores it ({self.state_path}).")


    @property
    def background_floor(self) -> Optional[torch.Tensor]:
        """
        [N_wvl] level subtracted from the sparse cube where the PSF model is shaped: in the loss of FitPSFModel / FineTuneCalibrator
        and in the initial (PSF-core) spectra of the sources. EstimateBackgroundFloor() sets it automatically after loading and
        repairing the cube. It can also be set by hand (one value per sparse wavelength, or one number). None removes it.

        A pedestal of the cube bends the fit: its loss compares the logarithms of the data and of the model and penalizes the model
        above the data, so where the cube sits below zero (an over-subtracted sky) the wings of the model are pushed down, and a
        positive pedestal (a cube without sky subtraction) is fitted as halo. The floor removes the pedestal without a PSF model.
        GetBackground() uses this first estimate until SimulateField() solves the background with the fluxes from the original
        cube. The solved level can lie on either side of the floor. The floor stays fixed for subsequent fits of the PSF.
        """
        return self._background_floor

    @background_floor.setter
    def background_floor(self, levels) -> None:
        if levels is not None:
            levels = torch.as_tensor(levels, dtype=self.cube_sparse.dtype).flatten().to(self.cube_sparse.device)
            if levels.numel() not in (1, self.N_wvl):
                raise ValueError(f"background_floor needs one value or one per sparse wavelength ({self.N_wvl}), got {levels.numel()}.")
            levels = levels.expand(self.N_wvl).clone()
        self._background_floor = levels
        self._refresh_background()
        # The initial (PSF-core) spectra of the sources follow the floor; once disentangled (SimulateField) they do not depend on it
        if self.sources is not None and self.sources.spectra_sparse_true is None:
            self.sources.spectra_sparse = self.ExtractSpectraFromCore(self.sources.table, self._fit_cube(), None)[0]


    def _fit_cube(self) -> torch.Tensor:
        """ [N_wvl, H, W] the sparse cube the PSF model is fitted to: minus background_floor inside the valid field (outside it the
            frame holds zeros, not data) """
        if self._background_floor is None:
            return self.cube_sparse
        return self.cube_sparse - self._background_floor.view(-1, 1, 1) * (self.valid_mask > 0)


    def EstimateBackgroundFloor(self, fraction: float = 1e-3, margin: int = 30) -> torch.Tensor:
        """
        Sets background_floor from the data alone and returns it [N_wvl]: per sparse wavelength, the level under which the fraction
        `fraction` of the pixels lies (0.1 % by default), i.e. the level whose subtraction leaves just a few pixels below zero. Taken
        on the valid field without a border of `margin` px (its noisy edge), leaving out the pixels equal to zero (no data: with them
        the plain minimum of a slice is 0 whatever its level) and the non-finite ones. A quantile, not the minimum, which follows
        isolated low pixels 1-3.5 counts further down.

        Called automatically after loading the cube. Call again to change the fraction or margin before FitPSFModel().
        """
        if not 0.0 <= fraction < 1.0:
            raise ValueError(f"fraction must be in [0, 1), got {fraction!r}.")
        valid = (self.valid_mask.squeeze() > 0).to(self.cube_sparse.device)
        inner = valid
        if margin > 0: # erosion: a pixel stays if every pixel within `margin` of it is valid (the frame border counts as invalid)
            outside = torch.nn.functional.pad((~valid).float()[None, None], (margin,) * 4, value=1.0)
            inner   = torch.nn.functional.max_pool2d(outside, 2 * margin + 1, stride=1)[0, 0] == 0
            if int(inner.sum()) < 100:
                inner = valid

        levels = []
        for image in self.cube_sparse:
            pixels = image[inner]
            pixels = pixels[torch.isfinite(pixels) & (pixels != 0)]
            if pixels.numel() == 0:
                raise ValueError("EstimateBackgroundFloor: a sparse slice has no data in the valid field.")
            levels.append(torch.quantile(pixels.float(), fraction))
        self.background_floor = torch.stack(levels)

        if self.verbose:
            print(f"Background floor ({fraction:.2%} quantile of the valid field): "
                  f"{np.array2string(self.background_floor.cpu().numpy(), precision=2, suppress_small=True)}")
        return self.background_floor


    # ------------------------------------------------------------------------------------------------------------------------------------
    # Background map
    # ------------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _map_axes(shape, H: int, W: int, device=None, dtype=torch.float32) -> tuple:
        """ The bilinear interpolation of a grid of nodes [my, mx] spread evenly over the frame, the first and the last on its edge
            pixels: gy [my, H], gx [mx, W]. The map is Σ nodes[a, b] · gy[a, y] · gx[b, x]; the weights of an axis add up to 1. """
        def axis(m, n):
            if m == 1:
                return torch.ones(1, n, device=device, dtype=dtype)
            nodes = torch.linspace(0, n - 1, m, dtype=torch.float64)
            hats  = 1 - (torch.arange(n, dtype=torch.float64)[None, :] - nodes[:, None]).abs() / (nodes[1] - nodes[0])
            return hats.clamp(min=0).to(device=device, dtype=dtype)
        return axis(shape[0], H), axis(shape[1], W)


    def _map_shape(self) -> tuple:
        """ (my, mx) nodes of the background map: one every background_map['spacing'] px at most """
        spacing = float(self.background_map['spacing'])
        if not spacing > 0:
            raise ValueError(f"background_map['spacing'] must be positive, got {spacing!r}.")
        return tuple(max(int(np.ceil((n - 1) / spacing)), 1) + 1 for n in self.cube_sparse.shape[-2:])


    def _render_map(self, nodes: torch.Tensor) -> torch.Tensor:
        """ [N, H, W] the map of the nodes [N, my, mx], on their device """
        gy, gx = self._map_axes(nodes.shape[-2:], *self.cube_sparse.shape[-2:], nodes.device, nodes.dtype)
        return torch.matmul(gy.T, nodes @ gx)


    def _interpolate_sparse(self, nodes: torch.Tensor, λ) -> torch.Tensor:
        """ Images [N_wvl, h, w] at the sparse wavelengths (nodes of a map, a residual of the field) -> [len(λ), h, w] at the
            wavelengths λ [nm]: linear in between, those of the first / last sparse wavelength beyond them """
        λ_sparse = torch.as_tensor(np.asarray(self.λ_sparse, dtype=np.float64).ravel())
        λ = torch.as_tensor(np.asarray(λ, dtype=np.float64).ravel())
        if len(λ_sparse) == 1:
            return nodes.expand(len(λ), -1, -1).clone()
        λ = λ.clamp(λ_sparse[0], λ_sparse[-1])
        i = torch.searchsorted(λ_sparse, λ, right=True).clamp(1, len(λ_sparse) - 1)
        t = ((λ - λ_sparse[i - 1]) / (λ_sparse[i] - λ_sparse[i - 1])).to(nodes).view(-1, 1, 1)
        i = i.to(nodes.device)
        return nodes[i - 1] * (1 - t) + nodes[i] * t


    def _map_nodes(self, regime: str, λ_ids=None) -> Optional[torch.Tensor]:
        """ [N, my, mx] the nodes of the structure of the background map of a regime (the map minus its level, which is in
            background_sparse / background_full) at the slices λ_ids (None: all); None when the background is a constant """
        nodes = (self._background_nodes or {}).get(regime)
        if nodes is None:
            return None
        if regime == 'sparse':
            return nodes if λ_ids is None else nodes[λ_ids]
        λ = np.asarray(self.λ_full, dtype=np.float64).ravel() # the structure of the sparse wavelengths, interpolated
        return self._interpolate_sparse(nodes, λ if λ_ids is None else λ[λ_ids])


    def _map_pixels(self) -> torch.Tensor:
        """ [H, W] bool: the pixels the background map is measured on (background_map). The discs around the sources are dropped
            when they leave fewer pixels than 3 per node of the map. """
        settings = self.background_map
        between  = self._between_sources_mask(settings['min_radius'], settings['max_radius'], settings['border_margin'])
        my, mx   = self._map_shape()
        if int(between.sum()) < 3 * my * mx:
            warnings.warn("Too few pixels are left between the sources for the background map (background_map): it is measured on "
                          "the whole valid field.")
            between = self._between_sources_mask(0, 0, 0)
        return between


    def _refresh_background(self) -> None:
        """ Fill unsolved regimes from the previous stage and discard display scales computed with an older background. """
        self.__dict__.pop('_display_mappings', None)
        if not self._disentangled['sparse']:
            self.background_sparse = (self.cube_sparse.new_zeros(self.N_wvl) if self.background_floor is None
                                      else self.background_floor.clone())
        if not self._disentangled['full']:
            levels = self.background_sparse.detach().cpu().view(-1, 1, 1)
            self.background_full = self._interpolate_sparse(levels, self.λ_full).flatten()
            nodes = self._map_nodes('sparse')
            self._background_nodes = {**(self._background_nodes or {}), 'full': None if nodes is None else nodes.detach().cpu()}


    def GetBackground(self, spectral: str = 'sparse', λ_ids=None) -> torch.Tensor:
        """
        The best available background for a regime ('sparse' or 'full'), ready to subtract from its original cube. Sparse starts
        with background_floor and full starts with the sparse estimate interpolated in wavelength. SimulateField() with
        disentangling replaces the estimate of its regime, keeping the other solved regime intact. Returns [N_λ, 1, 1] for a
        constant per wavelength (background 'median', 'lsq' or fixed values), [N_λ, H, W] for a map (background 'map'). On the
        device of background_sparse / background_full, which hold the level of the background per wavelength (for a map: its
        median over the valid field).

        λ_ids: only these slices of the regime (a slice or a list of indices), e.g. a part of the full cube: the map of the whole
        full spectrum takes as much memory as the cube.
        """
        regime = 'full' if self._is_full(spectral) else 'sparse'
        level  = (self.background_full if regime == 'full' else self.background_sparse).detach()
        level  = (level if λ_ids is None else level[λ_ids]).reshape(-1, 1, 1)
        nodes  = self._map_nodes(regime, λ_ids)
        return level if nodes is None else level + self._render_map(nodes.to(level))


    @property
    def is_disentangled(self) -> bool:
        """ True if the spectra of the sparse or full regime were disentangled with the current PSF model and sources. """
        return any(self._disentangled.values())

    @is_disentangled.setter
    def is_disentangled(self, value: bool) -> None:
        self._disentangled = {'sparse': bool(value), 'full': bool(value)}
        if not value:
            self._background_nodes = self._background_solved = None
            self._refresh_background()


    @property
    def λ_stride(self) -> int:
        """
        How the full-spectrum PSFs are computed, in SimulateField(full_spectrum=True), GetPSFs / Export(spectral='full') and
        SimulatePSFAtPosition(full_spectrum=True): 1 simulates every slice of the cube; N > 1 simulates one slice in N and interpolates
        the PSFs linearly along the wavelength in between (PSFModelNFM.SimulateSpectralRangeInterpolated). The simulated slices are the
        same whatever the wavelength batching, so a batched simulation equals a one-shot one.

        Against the exact simulation, the relative L2 error of the PSF slices is 2e-6 / 1e-5 / 5e-5 at most for 3 / 9 / 27 (one source,
        64 px), and the disentangled spectra of J0259-0901 change by 5e-6 / 3e-5 / 8e-5 of their median flux at most. GetPSFs(spectral=
        'full') is 2.7x / 5x / 8.5x faster there; SimulateField(full_spectrum=True) gains little with a few sources (1.1x for 3 sources:
        the disentangling itself dominates), more in a crowded field. See tests/test_MUSE_OB_interpolated_spectrum.py.

        Every method that takes λ_stride uses this value when given None. A PSF model without an interpolated simulation (Moffat)
        simulates every slice.
        """
        return self._λ_stride

    @λ_stride.setter
    def λ_stride(self, value: int) -> None:
        self._λ_stride = self._valid_λ_stride(value)


    @staticmethod
    def _valid_λ_stride(value) -> int:
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"λ_stride must be a positive integer, got {value!r}.")
        return int(value)


    def _resolve_λ_stride(self, λ_stride=None) -> int:
        """
        The λ_stride a call actually uses (and records): its own value, or the one of the observation (self.λ_stride) when None; 1 when
        the PSF model has no interpolated full-spectrum simulation (Moffat). Call it once the model is built.
        """
        λ_stride = self.λ_stride if λ_stride is None else self._valid_λ_stride(λ_stride)
        return λ_stride if hasattr(self.PSF_model, 'SimulateSpectralRangeInterpolated') else 1



    def _load_data(self):
        ''' Loads OB related parameters and data cubes. '''
        # We need to pre-process the data before using it with the model and asssociate the reduced telemetry - this is done by the LoadDataCache function
        # You need to run this function at least ones to generate the data cache file. Then, te function will automatically reduce it ones it's found
        spectral_cubes, spectral_info, data_cache, model_config = LoadCachedDataMUSE(self.raw_path, self.cube_path, self.cache_path, save_cache=True, device=self.device, verbose=True)   
        # Extract full and binned spectral cubes. Sparse cube selects a subset of binned wavelengths ranges
        self.cube_full = spectral_cubes["cube_full"]
        self.cube_stat = spectral_cubes["cube_stat"]
        cube_binned, valid_mask = spectral_cubes["cube_binned"], spectral_cubes["mask"]

        # NOTE: MUSE DATA units are [10^-20 erg s^-1 cm^-2 Å^-1].
        # cube_stat is a variance cube and therefore uses the squared DATA unit.

        # Compute the center of mass for valid mask assuming it's the center of the science field
        yy, xx = torch.where(valid_mask.squeeze() > 0)
        self.field_center = np.stack([xx.float().mean().item(), yy.float().mean().item()])[None,...] # [pix]
        del yy, xx

        self.reduced_telemetry = data_cache['All data'] # this is the telemetry reduced to the format compatible with the model, it can be used to update the model config with the actual telemetry values
        
        del data_cache # free up memory, we won't need the rest of the data cache for now, but it can be useful for debugging and further analysis if needed

        # To save memory and compute time, we don't need neither the full spectral cube, nor even the binned one. It's enough to have a sparse subset of spectral
        # slices that cover the whole wavelength range, which is enough to constrain the chromatic behavior of PSFs. It is referred to as "sparse" cube.
        λ_full,   Δλ_full   = spectral_info['λ_full'],   spectral_info['Δλ_full']
        λ_binned, Δλ_binned = spectral_info['λ_binned'], spectral_info['Δλ_binned']

        λ_bins = spectral_info['λ_bins'] # borders of the spectral bins

        # Here, it's assumed to be every 5th bin, but it can be changed to any other selection strategy
        self.ids_λ_sparse = np.arange(0, λ_binned.shape[-1], 5)
        λ_sparse  =  λ_binned[..., self.ids_λ_sparse]
        Δλ_sparse = Δλ_binned[..., self.ids_λ_sparse]

        self.cube_sparse = cube_binned[self.ids_λ_sparse, ...] # Select the sparse subset ofspectral slices
        self.N_wvl = self.cube_sparse.shape[0]
        self.N_wvl_full = self.cube_full.shape[0]

        # Since spectral bins are the sum, they need to be re-normalized to averages to be ≈ to the full spectrum values range
        flux_λ_norm = torch.tensor(Δλ_full / Δλ_sparse, device=self.device, dtype=torch.float32)
        self.cube_sparse *= flux_λ_norm[:, None, None]
        
        self.λ_full   = λ_full
        self.λ_sparse = λ_sparse
        self.λ_bins   = λ_bins
        self.stat_unit = spectral_info["stat_unit"]

        # Headers of the reduced cube (only the headers are read): the primary one for the observation info, the DATA one for the WCS and units
        self.primary_header, self.cube_header = self._read_cube_headers(self.cube_path)
        self.flux_unit = self.cube_header.get('BUNIT', '10**(-20)*erg/s/cm**2/Angstrom') if self.cube_header is not None else ''
        
        # torch.from_numpy shares storage with the numpy array (zero-copy on CPU)
        self.cube_full = torch.from_numpy(self.cube_full).to(device='cpu', dtype=torch.float32)
        self.cube_stat = torch.from_numpy(self.cube_stat).to(device='cpu', dtype=torch.float32)
        
        self.model_config = model_config #TODO: make config (re-)initialization more flexible
        self.valid_mask = valid_mask

        # Channels [start, end) of the full cube which make up every sparse slice
        self.bins_sparse = spectral_bin_edges(self.λ_bins, self.λ_full)[self.ids_λ_sparse]

        if self.bad_voxel_params is not None:
            self._mask_bad_voxels()


    @staticmethod
    def _read_cube_headers(cube_path) -> tuple[Optional[fits.Header], Optional[fits.Header]]:
        """ Primary and DATA headers of the reduced cube, or None where they cannot be read. """
        if cube_path is None:
            return None, None
        try:
            with fits.open(cube_path) as hdul:
                primary = hdul[0].header.copy()
                data    = (hdul['DATA'] if 'DATA' in hdul else hdul[1]).header.copy()
            return primary, data
        except Exception as e:
            warnings.warn(f"Could not read the headers of '{cube_path}': {e}. The exported products will have no sky coordinates.")
            return None, None


    def _celestial_wcs(self) -> Optional[WCS]:
        """ The celestial WCS of the science cube, None if the cube has none. """
        if self.cube_header is None:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FITSFixedWarning)
            try:
                wcs = WCS(self.cube_header)
            except Exception:
                return None
        return wcs.celestial if wcs.has_celestial else None


    def _mask_bad_voxels(self, verbose: bool = True) -> None:
        """
        Finds the bad voxels of the full cube and removes them from the sparse cube: the sparse slices are bin averages, in which every
        bad voxel is replaced by a local estimate from the good voxels of the same pixel (repair_binned_slices). The full cube is not
        modified, the bad voxels get zero weight in mask_full instead (see _zero_bad_voxels).
        """
        start = time.time()
        self.bad_voxel_table, info = detect_bad_voxels(
            self.cube_full, self.cube_stat, self.valid_mask.squeeze(), device=self.device, return_info=True, **self.bad_voxel_params
        )
        self._bright_regime = {'row': info['bright_row'], 'mask': info['bright_mask']}
        repaired = repair_binned_slices(self.cube_sparse, self.cube_full, self.cube_stat, self.bad_voxel_table, self.bins_sparse)

        if verbose:
            counts = self.bad_voxel_table['kind'].value_counts()
            kinds  = ', '.join(f"{int(counts.get(kind, 0))} {kind}" for kind in ('stat', 'dip', 'spike', 'flicker'))
            print(f"Bad voxels: {len(self.bad_voxel_table)} ({kinds}), {repaired['repaired']} sparse pixels repaired, {time.time() - start:.1f} s")


    def _in_bright_regime(self, wavelength_id: int, y: int, x: int) -> bool:
        """ True if the bad-voxel detection tested this voxel as a bright pixel (flicker), not for an isolated spike. """
        if self._bright_regime is None:
            return False
        row = int(self._bright_regime['row'][y, x])
        return row >= 0 and bool(self._bright_regime['mask'][row, wavelength_id])


    @property
    def cube_std(self) -> Optional[torch.Tensor]:
        """
        Per-voxel standard deviation derived from the MUSE STAT variance cube.

        It is computed on access to avoid permanently storing a second
        full-resolution uncertainty cube in memory.
        """
        if self.cube_stat is None:
            return None
        return torch.sqrt(torch.clamp(self.cube_stat, min=0))


    # TODO: separete mask for the bad PSF peaks
    def _bad_voxel_indices(self) -> torch.Tensor:
        """ [N, 3] (wavelength index, y, x) in the full cube of the bad voxels found when the cube was loaded (bad_voxel_table) and of the
            automatically classified hot voxels of FilterHotPixels() (hot_pixel_table). """
        tables = []
        if self.bad_voxel_table is not None and not self.bad_voxel_table.empty:
            tables.append(self.bad_voxel_table)
        if self.hot_pixel_table is not None and not self.hot_pixel_table.empty:
            tables.append(self.hot_pixel_table[self.hot_pixel_table["auto_mask"]])
        tables = [rows[["wavelength_index", "y", "x"]].to_numpy(dtype=np.int64, copy=True) for rows in tables if not rows.empty]
        return torch.as_tensor(np.concatenate(tables) if tables else np.zeros((0, 3), dtype=np.int64))


    def _zero_bad_voxels(self, mask: torch.Tensor) -> torch.Tensor:
        """ Sets to zero, in a good-pixel mask of the full cube, the bad voxels (see _bad_voxel_indices). """
        indices = self._bad_voxel_indices().to(mask.device)
        mask[indices[:, 0], indices[:, 1], indices[:, 2]] = 0
        return mask


    def _detection_weights(self) -> torch.Tensor:
        """
        Weight of every full-resolution spectral channel in the image DetectSources() works on, cube_sparse.sum(0).

        Each sparse slice is the average of the full cube over one spectral bin: a channel of a selected bin weighs
        1 / (number of channels in the bin), the channels of all other bins do not contribute to the detection.
        """
        weights = np.zeros(len(self.λ_full), dtype=np.float32)
        for start, end in self.bins_sparse:
            weights[start:end] = 1.0 / max(end - start, 1)

        return torch.from_numpy(weights)


    @torch.no_grad()
    def FilterHotPixels(
        self,
        coordinates=None,
        spectral_half_window: int = 11,
        exclude_radius: int = 1,
        variance_floor=0.0,
        variance_scale: float = 1.0,
        z_threshold: float = 6.0,
        curvature_threshold: float = 5.0,
        high_z_threshold: float = 12.0,
        high_curvature_threshold: float = 8.0,
        support_z_threshold: float = 2.0,
        high_max_support: int = 2,
        ordinary_max_support: int = 4,
        spectral_compactness_threshold: float = 0.65,
        spatial_radius: int = 2,
        spatial_central_fraction_threshold: float = 0.2,
        spatial_r_eff_threshold: float = 1.25,
        detection_fraction_threshold: float = 0.5,
        protected_source_ids=None,
        filter_sources: bool = False,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Detect spectrally sharp hot-pixel artifacts at selected field positions.

        The detector is intended to run after :meth:`DetectSources`. By default
        it examines the peak spaxel of every row in ``sources_table``; explicit
        ``(x, y)`` coordinates may be supplied instead. It does not modify the
        science or STAT cubes.

        For each position, the procedure:

        1. builds a leave-one-out spectral median baseline, excluding the
           candidate channel and ``exclude_radius`` adjacent channels;
        2. whitens the positive residual with the MUSE STAT variance;
        3. computes the variance-normalized three-point spectral curvature;
        4. measures spectral support and central-channel compactness;
        5. measures central-pixel fraction and effective radius in the
           spectral-residual image plane.

        Candidates are classified as ``high_confidence``, ``ordinary``,
        ``ambiguous``, ``protected`` or ``bright``. High-confidence and
        ordinary candidates have ``auto_mask=True``; ambiguous, spatially
        PSF-like narrow features and explicitly protected sources are
        retained. ``bright`` candidates sit on pixels which the load-time
        bad-voxel detection (``bad_voxel_table``) tested for flicker: a spike
        it kept is the good state of a flickering pixel, so it is retained.
        Automatically classified voxels are also applied to ``mask_full`` when
        it exists and will be applied when :meth:`ExtractSources` creates it
        later.

        A flagged voxel does not make its source a false detection: the peak
        spaxel of a bright star has thousands of channels which are sharp at
        the STAT noise level (e.g. a flickering core), so a few of them are
        flagged. ``detection_fraction`` is the share of a candidate voxel in
        the flux its source has in the detection image, ``cube_sparse.sum(0)``;
        only a source whose artifacts carry most of that flux is a hot pixel.

        Parameters
        ----------
        coordinates : array-like, optional
            Candidate positions as ``[[x, y], ...]``. Defaults to source peaks.
            ``filter_sources=True`` is only supported for the default source
            positions.
        spectral_half_window : int
            Number of channels on each side used for the local baseline and
            support measurements. Values around 7--15 are appropriate first
            choices for MUSE.
        exclude_radius : int
            Exclude ``k-exclude_radius`` through ``k+exclude_radius`` from the
            baseline so a compact artifact cannot bias its own prediction.
        variance_floor : float or broadcastable array
            Additional empirical standard-deviation floor in DATA units.
        variance_scale : float
            Multiplicative correction applied to pipeline standard deviations.
        protected_source_ids : int, str or a sequence of them, optional
            IDs or names of sources known to be astrophysical. Their candidates are reported
            as ``protected`` but are never automatically masked or removed.
        detection_fraction_threshold : float
            A source is a hot-pixel detection if its automatically classified
            artifacts carry more than this fraction of its flux in the
            detection image. Used by ``filter_sources``.
        filter_sources : bool
            Remove source-table rows whose detection is explained by
            automatically classified artifacts (see
            ``detection_fraction_threshold``). Prefer running this before
            :meth:`ExtractSources`.

        Returns
        -------
        pandas.DataFrame
            One row per candidate voxel, including spectral/spatial scores,
            ``detection_fraction``, classification, and ``auto_mask``.
        """

        if spectral_half_window < 2:
            warnings.warn("spectral_half_window must be at least 2.")
            spectral_half_window = 2
        
        if exclude_radius < 0 or exclude_radius >= spectral_half_window:
            raise ValueError("exclude_radius must satisfy 0 <= exclude_radius < spectral_half_window.")
        
        if spatial_radius < 0:
            raise ValueError("spatial_radius must be non-negative.")
        
        if variance_scale <= 0:
            raise ValueError("variance_scale must be positive.")

        if detection_fraction_threshold <= 0:
            raise ValueError("detection_fraction_threshold must be positive.")
        
        if high_z_threshold < z_threshold or high_curvature_threshold < curvature_threshold:
            raise ValueError("High-confidence thresholds cannot be lower than ordinary thresholds.")

        using_source_table = coordinates is None

        if using_source_table:
            if self.sources_table is None or len(self.sources_table) == 0:
                raise ValueError("No candidate coordinates are available. Run DetectSources() or pass coordinates explicitly.")

            coordinates_np = self.sources_table[["x_peak", "y_peak"]].to_numpy(dtype=float)
            coordinate_ids = self.sources_table.index.to_numpy(dtype=int)
            # Source IDs or names, resolved against the catalog (an unknown one raises a KeyError)
            protected_source_ids = set() if protected_source_ids is None else set(self._resolve_ids(protected_source_ids))

        else:
            coordinates_np = np.asarray(coordinates, dtype=float)
            
            if coordinates_np.ndim == 1:
                coordinates_np = coordinates_np[None, :]
            
            if coordinates_np.ndim != 2 or coordinates_np.shape[1] != 2:
                raise ValueError("coordinates must have shape (N, 2) in (x, y) order.")
            
            if filter_sources:
                raise ValueError("filter_sources=True requires coordinates=None so rows map to sources_table.")

            if protected_source_ids is not None:
                raise ValueError("protected_source_ids requires coordinates=None.")

            protected_source_ids = set()
            coordinate_ids = np.full(len(coordinates_np), -1, dtype=int)

        n_wvl, height, width = self.cube_full.shape
        if n_wvl <= 2 * spectral_half_window:
            raise ValueError(f"The cube must contain more than {2 * spectral_half_window} wavelength channels for the requested window.")
        
        xy = np.rint(coordinates_np).astype(np.int64)
        in_bounds = ( (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height) )
        
        if not np.all(in_bounds):
            bad = np.flatnonzero(~in_bounds).tolist()
            raise ValueError(f"Candidate coordinate rows outside the cube: {bad}")

        x_ids = torch.as_tensor(xy[:, 0], dtype=torch.long)
        y_ids = torch.as_tensor(xy[:, 1], dtype=torch.long)
        spectra = self.cube_full[:, y_ids, x_ids].T.contiguous()
        variance = self.cube_stat[:, y_ids, x_ids].T.contiguous()

        m = spectral_half_window
        scores = spectral_outlier_scores(
            spectra, variance,
            half_window         = m,
            exclude_radius      = exclude_radius,
            support_z_threshold = support_z_threshold,
            variance_floor      = variance_floor,
            variance_scale      = variance_scale,
        )
        residual, z_residual, curvature_z = scores['residual'], scores['z_residual'], scores['z_curvature']
        spectral_support, spectral_compactness, valid_spectral_range = scores['support'], scores['compactness'], scores['valid_range']
        valid_positions = self.valid_mask.squeeze().detach().cpu().bool()[y_ids, x_ids]

        # Flux of every position in the detection image and the weights of the full-cube channels in it
        sparse_device     = self.cube_sparse.device
        detection_flux    = torch.nan_to_num(self.cube_sparse[:, y_ids.to(sparse_device), x_ids.to(sparse_device)]).sum(dim=0).cpu()
        detection_weights = self._detection_weights()

        candidate_mask = (
            (z_residual > z_threshold)
            & (curvature_z > curvature_threshold)
            & valid_spectral_range.unsqueeze(0)
            & valid_positions.unsqueeze(1)
        )
        candidate_ids = torch.nonzero(candidate_mask, as_tuple=False)

        columns = [
            "source_id", "x", "y", "wavelength_index", "wavelength_nm", "residual", "z_residual", "z_curvature", "spectral_support",
            "spectral_compactness", "spatial_central_fraction", "spatial_r_eff", "spatial_compact", "detection_fraction",
            "classification", "auto_mask",
        ]
        rows = []
        
        for position_id_t, wavelength_id_t in candidate_ids:
            position_id   = int(position_id_t)
            wavelength_id = int(wavelength_id_t)
            x = int(xy[position_id, 0])
            y = int(xy[position_id, 1])

            y0 = max(0, y - spatial_radius)
            y1 = min(height, y + spatial_radius + 1)
            x0 = max(0, x - spatial_radius)
            x1 = min(width, x + spatial_radius + 1)

            neighbor_ids = torch.cat([
                torch.arange(wavelength_id - m, wavelength_id - exclude_radius),
                torch.arange(wavelength_id + exclude_radius + 1, wavelength_id + m + 1),
            ])
            
            patch_baseline = torch.quantile(self.cube_full[neighbor_ids, y0:y1, x0:x1], 0.5, dim=0)
            patch_residual = self.cube_full[wavelength_id, y0:y1, x0:x1] - patch_baseline
            patch_positive = patch_residual.clamp_min(0)
            patch_sum      = patch_positive.sum()

            if patch_sum > 0:
                cy, cx = y - y0, x - x0
                central_fraction = float(patch_positive[cy, cx] / patch_sum)
                yy, xx = torch.meshgrid(
                    torch.arange(y0, y1, dtype=patch_positive.dtype),
                    torch.arange(x0, x1, dtype=patch_positive.dtype),
                    indexing="ij",
                )
                r2 = (xx - x) ** 2 + (yy - y) ** 2
                spatial_r_eff = float(torch.sqrt((patch_positive * r2).sum() / patch_sum))
            else:
                central_fraction = np.nan
                spatial_r_eff    = np.nan

            spatial_compact = (
                np.isfinite(central_fraction)
                and np.isfinite(spatial_r_eff)
                and central_fraction >= spatial_central_fraction_threshold
                and spatial_r_eff <= spatial_r_eff_threshold
            )
            z_value = float(z_residual[position_id, wavelength_id])
            curvature_value = float(curvature_z[position_id, wavelength_id])
            support = int(spectral_support[position_id, wavelength_id])
            compactness = float(spectral_compactness[position_id, wavelength_id])

            high_confidence = (
                z_value > high_z_threshold 
                and curvature_value > high_curvature_threshold
                and support <= high_max_support
            )
            ordinary = (
                support <= ordinary_max_support
                and (compactness >= spectral_compactness_threshold or spatial_compact)
            )

            source_id = int(coordinate_ids[position_id])
            
            if source_id in protected_source_ids:
                classification = "protected"
                auto_mask = False

            elif self._in_bright_regime(wavelength_id, y, x):
                # Bright pixels are tested when the cube is loaded: a spike which that test kept is the good state of a flickering pixel
                classification = "bright"
                auto_mask = False
                
            elif high_confidence:
                classification = "high_confidence"
                auto_mask = True
                
            elif ordinary:
                classification = "ordinary"
                auto_mask = True
            else:
                # A spectrally significant candidate that is broad or spatially
                # PSF-like may be a genuine unresolved emission-line source.
                classification = "ambiguous"
                auto_mask = False

            wavelength_nm = (
                float(self.λ_full[wavelength_id])
                if self.λ_full is not None else np.nan
            )
            # Share of this voxel in the detection-image flux of its position (undefined where that flux is not positive)
            position_flux = float(detection_flux[position_id])
            detection_fraction = (
                float(detection_weights[wavelength_id] * residual[position_id, wavelength_id]) / position_flux
                if position_flux > 0 else np.nan
            )
            rows.append({
                "source_id": source_id,
                "x": x,
                "y": y,
                "wavelength_index": wavelength_id,
                "wavelength_nm": wavelength_nm,
                "residual": float(residual[position_id, wavelength_id]),
                "z_residual": z_value,
                "z_curvature": curvature_value,
                "spectral_support": support,
                "spectral_compactness": compactness,
                "spatial_central_fraction": central_fraction,
                "spatial_r_eff": spatial_r_eff,
                "spatial_compact": spatial_compact,
                "detection_fraction": detection_fraction,
                "classification": classification,
                "auto_mask": auto_mask,
            })

        self.hot_pixel_table = pd.DataFrame(rows, columns=columns)
        if not self.hot_pixel_table.empty:
            self.hot_pixel_table.sort_values(
                ["auto_mask", "z_residual"], ascending=[False, False], inplace=True
            )
            self.hot_pixel_table.reset_index(drop=True, inplace=True)

        if hasattr(self, "mask_full") and self.mask_full is not None:
            self._zero_bad_voxels(self.mask_full)

        removed_ids = []
        if filter_sources and not self.hot_pixel_table.empty:
            # A source is removed only if its artifacts explain its detection, not as soon as it contains one flagged voxel
            artifact_fraction = (
                self.hot_pixel_table[self.hot_pixel_table["auto_mask"]]
                .groupby("source_id")["detection_fraction"]
                .sum()
            )
            removed_ids = artifact_fraction.index[artifact_fraction > detection_fraction_threshold].astype(int).tolist()
            if removed_ids:
                self.DeleteSources(removed_ids)

        if verbose:
            counts = self.hot_pixel_table["classification"].value_counts()
            print(
                f"Hot-pixel candidates: {len(self.hot_pixel_table)} "
                f"({int(counts.get('high_confidence', 0))} high-confidence, "
                f"{int(counts.get('ordinary', 0))} ordinary, "
                f"{int(counts.get('ambiguous', 0))} ambiguous, "
                f"{int(counts.get('protected', 0))} protected, "
                f"{int(counts.get('bright', 0))} bright)."
            )
            if filter_sources:
                print(f"Sources removed as hot-pixel detections: {removed_ids if removed_ids else 'none'}.")

        return self.hot_pixel_table.copy()


    def _detect_bad_exposures(self, overexposure_threshold=1500, low_SNR_threshold=25):
        """
        This function detects bright pixels which appear to flicker across spectral slices.
        This may mean that the source is affected by charge overflow of cosmic rays.
        """
        radius = 16

        box_size = np.round(radius * 2 + 4).astype(int)
        # Sources whose box is mostly NaN (edge of the valid field, NaN regions of the cube) are skipped by extract_ROIs: valid_ids
        # are the positions (in self.sources order) of the sources it kept
        ROIs_0, coords_loc_0, _, valid_ids = extract_ROIs(self.cube_full, self.sources.table, box_size=box_size)

        N_src, N_wvl = len(self.sources), self.cube_full.shape[0]

        # The masks are defined for all sources: a source without a usable ROI gets no flicker / exposure flags (only the Na gap)
        anomalous_mask    = torch.zeros((N_src, N_wvl), dtype=torch.bool)
        overexposure_mask = torch.zeros((N_src, N_wvl), dtype=torch.bool)
        low_SNR_mask      = torch.zeros((N_src, N_wvl), dtype=torch.bool)
        Na_mask           = torch.zeros((N_src, N_wvl), dtype=torch.bool)
        Na_mask[:, NA_GAP_SLICES[0]:NA_GAP_SLICES[1]] = True

        if len(valid_ids) < N_src:
            skipped = [self._label(self.sources.table['ID'].iloc[i]) for i in range(N_src) if i not in valid_ids]
            warnings.warn(f"Flicker detection skipped for sources {skipped}: their {box_size}x{box_size} ROI in the full cube is mostly NaN.")

        if len(valid_ids) == 0:
            return anomalous_mask, overexposure_mask, low_SNR_mask, Na_mask

        # Stack the valid ROIs into a batch: [N_valid, N_wvl, H, W]
        ROIs_batch = torch.stack(ROIs_0)

        # Central pixel coordinates per source
        cps = torch.tensor([[int(np.round(np.sum(c[0]))/2), int(np.round(np.sum(c[1]))/2)] for c in coords_loc_0])  # [N_valid, 2]

        # Flicker detection itself is shared with the STD-star tools (data_processing/MUSE_data_utils.py)
        masks = detect_flickering_peaks(
            ROIs_batch, cps,
            overexposure_threshold = overexposure_threshold,
            low_SNR_threshold      = low_SNR_threshold,
            roi_coords   = coords_loc_0,
            source_table = self.sources.table.iloc[valid_ids],
        )
        valid_ids = torch.as_tensor(valid_ids, dtype=torch.long)
        for full, part in zip((anomalous_mask, overexposure_mask, low_SNR_mask, Na_mask), masks):
            full[valid_ids] = part.cpu()

        return anomalous_mask, overexposure_mask, low_SNR_mask, Na_mask


    def _mask_bad_peaks(self, bad_slices_mask):
        """ This function creates a mask for the full cube, marking bad pixels at the source peak positions in local ROI coordinates. """

        coords_loc    = self.sources.slices_local
        coords_global = self.sources.slices_global

        # Compute central pixel coordinates per source from local ROI coordinates
        cps = torch.tensor([
            [int(np.round(np.sum(c[0]))/2), int(np.round(np.sum(c[1]))/2)] for c in coords_loc
        ])  # [N_src, 2]
        
        # Compute cube-wide bad pixels mask using add_ROIs
        # Create a mask cube where bad pixels are marked as 1.0 and good pixels as 0.0
        bad_mask_ROIs = []
        for i in range(len(self.sources)):
            # Use PSF_size for consistent ROI shape
            roi_shape = (self.cube_full.shape[0], self.PSF_size, self.PSF_size)
            
            roi_mask = torch.zeros(roi_shape, dtype=torch.float32, device=self.cube_full.device)
            # Mark bad pixels at the source peak position in local ROI coordinates
            roi_mask[bad_slices_mask[i], cps[i, 0], cps[i, 1]] = 1.0
            bad_mask_ROIs.append(roi_mask)
        
        # Use add_ROIs to combine all ROI masks into the full cube
        # The global coordinates (coords_global) map ROI local positions to image global positions
        mask_full = add_ROIs(torch.zeros_like(self.cube_full, dtype=torch.float32), bad_mask_ROIs, coords_loc, coords_global)
        
        # Convert to boolean mask (True = bad pixel)
        return mask_full > 0.5


    def AddSourcesToModelConfig(self):
        # TODO: properly manage per-source variables in NFM_wrapper if sources are added/deleted
        pixel_scale = self.model_config['sensor_science']['PixelScale'] # [mas/pix]
        
        # Sources coordinates that can be understood by TipTorch model
        # Computed relativeto the center of the field, which is assumed to be a CoG of valid pixels' mask
        sources_coords  = np.stack([self.sources.table['x_peak'].values, self.sources.table['y_peak'].values], axis=1)
        sources_coords -= self.field_center
        sources_coords  = sources_coords * pixel_scale / rad2mas  # [pix] -> [rad]

        # Convert to zenith and azimuth angles. TipTorch's x axis is the image row axis and its y axis the column axis (see the TipTorch
        # class docstring), while (x_peak, y_peak) are (column, row): the azimuth is counted from the row axis towards the column axis
        sources_zenith  = np.arctan(np.sqrt(sources_coords[:,0]**2 + sources_coords[:,1]**2)) * rad2arc # [arcsec]
        sources_azimuth = np.degrees(np.arctan2(sources_coords[:,0], sources_coords[:,1]))  # [deg]

        # Update the model config with the sources coordinates
        self.model_config['sources_science']['Zenith']  = torch.tensor(sources_zenith,  device=self.device).unsqueeze(-1)
        self.model_config['sources_science']['Azimuth'] = torch.tensor(sources_azimuth, device=self.device).unsqueeze(-1)


    def ExtractSpectraFromCore(self, sources_table, cube_sparse, cube_full):
        """ This function is used to extract an approximate spectrum for each source before spectral disentangling via SimulateField()."""
        if len(sources_table) == 0:
            raise ValueError("No sources detected. Please (re-)run DetectSources() or AddSources() before initializing sources info.")
        
        # Contains the spectrum per source AVERAGED across the PSF core pixels. The core mask here must match EXACTLY the one
        # used for the flux normalization factor estimation later
        N_src = len(sources_table)
        # GetSpectrum takes the first two entries of a row as (x, y): pass the coordinates alone, whatever the column order of the table
        coords = sources_table[['x_peak', 'y_peak']].to_numpy(dtype=float)
        # This one is stored in RAM to save VRAM since it's only used for visualization and evaluation
        spectra_full = None
        if cube_full is not None: # None: the sparse spectra alone
            spectra_full = [GetSpectrum(cube_full, coords[i], radius=self.flux_core_radius, mask_type='square') for i in range(N_src)]
            spectra_full = np.stack(spectra_full, axis=0)
            spectra_full = torch.tensor(spectra_full, device='cpu', dtype=torch.float32)
        # This one is stored in VRAM since it's used for fitting and needs to be on the same device as the model
        spectra_sparse = [GetSpectrum(cube_sparse, coords[i], radius=self.flux_core_radius, mask_type='square') for i in range(N_src)]
        spectra_sparse = torch.stack(spectra_sparse, dim=0)
        
        return spectra_sparse, spectra_full


    # ------------------------------------------------------------------------------------------------------------------------------------
    # Sources catalog
    # ------------------------------------------------------------------------------------------------------------------------------------
    @property
    def sources_table(self) -> Optional[pd.DataFrame]:
        """
        The catalog of sources: one row per source, indexed by a stable integer 'ID' (IDs are never renumbered or reused), with the columns
        'x_peak', 'y_peak' (pixels of the science cube, 0-based), 'peak_value' (brightness in the detection image), 'weight' (relative
        contribution to the PSF fit, 0 = simulated but not fitted) and 'name' (optional label, unique). It can be edited in place
        (e.g. ob.sources_table.loc[3, 'weight'] = 0) or replaced: the extracted data and the PSF model follow on next use.
        """
        return self._sources_table


    @sources_table.setter
    def sources_table(self, table: Optional[pd.DataFrame]) -> None:
        self._sources_table = None if table is None else self._normalize_catalog(table)


    def _normalize_catalog(self, table: pd.DataFrame) -> pd.DataFrame:
        """ Validates a catalog and completes its optional columns (see sources_table). """
        table = table.copy()
        if 'ID' in table.columns:
            table = table.set_index('ID')
        table = table.drop(columns=['src_id'], errors='ignore')

        missing = {'x_peak', 'y_peak'} - set(table.columns)
        if missing:
            raise ValueError(f"The sources table needs the columns {sorted(missing)}.")
        try:
            ids = table.index.to_numpy().astype(int)
        except (TypeError, ValueError) as exc:
            raise ValueError("Source IDs (the index of sources_table) must be integers: put labels in the 'name' column.") from exc
        repeated = pd.Series(ids)[pd.Series(ids).duplicated()]
        if len(repeated):
            raise ValueError(f"Source IDs must be unique, repeated: {sorted(set(repeated.tolist()))}.")
        table.index = pd.Index(ids, name='ID')

        table['name'] = table['name'].fillna('').astype(str) if 'name' in table.columns else ''
        names = table.loc[table['name'] != '', 'name']
        if names.duplicated().any():
            raise ValueError(f"Source names must be unique, repeated: {sorted(set(names[names.duplicated()]))}.")

        if 'weight' not in table.columns:
            table['weight'] = 1.0
        if 'peak_value' not in table.columns:
            # Brightness in the detection image (the white-light sparse cube), as measured by DetectSources()
            white = torch.nan_to_num(self.cube_sparse).sum(dim=0).cpu().numpy()
            xs = np.clip(np.rint(table['x_peak'].to_numpy(float)).astype(int), 0, white.shape[1] - 1)
            ys = np.clip(np.rint(table['y_peak'].to_numpy(float)).astype(int), 0, white.shape[0] - 1)
            table['peak_value'] = white[ys, xs]

        # x_peak, y_peak first: some helpers read a row's first two entries as the position
        first = ['x_peak', 'y_peak', 'peak_value', 'weight', 'name']
        table = table[first + [c for c in table.columns if c not in first]]

        if len(ids):
            self._next_source_id = max(self._next_source_id, int(ids.max()) + 1)
        return table


    def _resolve_ids(self, src=None) -> list[int]:
        """ Source IDs from an ID, a name, or a list of them; None selects all the sources of the catalog. """
        table = self.sources_table
        if table is None or len(table) == 0:
            raise ValueError("There are no sources: run DetectSources() or AddSources() first.")
        if src is None:
            return table.index.tolist()

        ids = []
        for item in ([src] if self._is_single(src) else list(src)):
            if isinstance(item, str):
                match = table.index[table['name'] == item]
                if len(match) == 0:
                    known = [n for n in table['name'] if n]
                    raise KeyError(f"No source named '{item}'. Named sources: {known if known else 'none'}.")
                ids.append(int(match[0]))
            else:
                if int(item) not in table.index:
                    raise KeyError(f"No source with ID {item}. IDs in the catalog: {table.index.tolist()}.")
                ids.append(int(item))
        return ids


    @staticmethod
    def _is_single(src) -> bool:
        """ True for a single source ID or name, False for a list of them (or None). """
        return isinstance(src, (str, int, np.integer))


    def _positions(self, ids: list[int]) -> list[int]:
        """ Positions of the sources 'ids' in the extracted sources (rows of self.sources and of the PSF model). """
        lookup = {int(ID): i for i, ID in enumerate(self.sources.table['ID'])}
        missing = [ID for ID in ids if ID not in lookup]
        if missing:
            raise KeyError(f"Sources {missing} are not in the extracted sources.")
        return [lookup[ID] for ID in ids]


    def _label(self, ID) -> str:
        """ The name of a source if it has one, its ID otherwise. """
        table = self.sources_table
        if table is not None and ID in table.index and table.at[ID, 'name']:
            return table.at[ID, 'name']
        return str(ID)


    @staticmethod
    def _source_geometry(table: pd.DataFrame) -> pd.DataFrame:
        """ (ID, x_peak, y_peak) of a table with an 'ID' column: what the extracted data and the PSF model depend on. """
        return table[['ID', 'x_peak', 'y_peak']].reset_index(drop=True).copy()


    @staticmethod
    def _same_geometry(a: Optional[pd.DataFrame], b: Optional[pd.DataFrame]) -> bool:
        if a is None or b is None or len(a) != len(b):
            return False
        return (
            np.array_equal(a['ID'].to_numpy(dtype=int), b['ID'].to_numpy(dtype=int))
            and np.allclose(a['x_peak'].to_numpy(dtype=float), b['x_peak'].to_numpy(dtype=float))
            and np.allclose(a['y_peak'].to_numpy(dtype=float), b['y_peak'].to_numpy(dtype=float))
        )


    def DetectSources(self, nsigma=35, threshold='auto', filter_hot_pixels=True, verbose=False):
        """
        Detects point sources in the white-light image of the sparse cube and replaces the catalog (sources_table) with them, sorted by
        brightness, with the IDs 0, 1, ... Detections explained by hot pixels are removed when filter_hot_pixels is set (their IDs are not
        reused). TipTorch's detection is basic: a catalog from a dedicated tool can be assigned to sources_table instead.
        """
        table = DetectSources(
            self.cube_sparse,
            threshold = threshold,
            nsigma = nsigma,
            box_size = 11,
            sort_by_brightness = True,
            weight_from_flux = False,
            verbose = verbose
        )
        self._next_source_id = 0 # a new catalog starts again from 0
        self.sources_table = table

        # Hot pixels are sometimes detected as sources. Filter them out
        if filter_hot_pixels and len(self.sources_table) > 0:
            _ = self.FilterHotPixels(filter_sources=True, verbose=verbose)
            if len(self.sources_table) == 0:
                warnings.warn("All detected sources were removed as hot pixels: check hot_pixel_table or use filter_hot_pixels=False.")

        elif len(self.sources_table) == 0:
            warnings.warn("No sources detected: lower nsigma / threshold or add the sources with AddSources().")

        if self.verbose and len(self.sources_table) > 0:
            print(f"Detected {len(self.sources_table)} sources, IDs {self.sources_table.index.tolist()}.")


    def AddSources(
        self,
        sources_coords: list | np.ndarray | tuple,
        weights: float | list | np.ndarray | None = None,
        names:   str | list | None = None,
        fit:     bool | list | None = None,
    ) -> list[int]:
        """
        Adds sources to the catalog and returns their IDs.

        Parameters
        ----------
        sources_coords : [[x, y], ...] or [x, y]
            Positions in pixels of the science cube (0-based), as x_peak / y_peak in sources_table.
        names : str or list of str, optional
            Labels, unique in the catalog. Every method accepts a name wherever it accepts an ID.
        fit : bool or list of bool, optional
            False adds the source to the simulation only (weight 0): the PSF is fitted on the other sources and extrapolated to it, as for
            a science target. True, the default, uses it in the PSF fit as well.
        weights : float or list, optional
            Relative contributions to the PSF fit, instead of fit (0 excludes a source). Default 1, as for the detected sources.
        """
        coords = np.asarray(sources_coords, dtype=float)
        if coords.ndim == 1:
            coords = coords[np.newaxis, :]
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("sources_coords must be [x, y] or [[x0, y0], [x1, y1], ...].")
        N = len(coords)

        if fit is not None:
            if weights is not None:
                raise ValueError("Give either fit or weights, not both.")
            weights = np.where(np.broadcast_to(np.asarray(fit, dtype=bool), (N,)), 1.0, 0.0)

        names = [''] * N if names is None else ([names] if isinstance(names, str) else list(names))
        if len(names) != N:
            raise ValueError(f"{len(names)} names for {N} sources.")

        new = AddSources(self.cube_sparse, coords, None, weights=weights, weight_from_flux=False)
        new.index = pd.Index(np.arange(self._next_source_id, self._next_source_id + N), name='ID')
        new['name'] = [str(n) for n in names]

        if self.sources_table is None or len(self.sources_table) == 0:
            self.sources_table = new
        else:
            self.sources_table = pd.concat([self.sources_table, new])
        return new.index.tolist()


    def NameSources(self, names: dict) -> None:
        """ Sets source names: {ID or current name: new name}. Names must be unique; '' removes a name. """
        table = self.sources_table.copy()
        for src, name in names.items():
            table.loc[self._resolve_ids(src)[0], 'name'] = str(name)
        self.sources_table = table


    def DeleteSources(self, src_ids) -> None:
        """
        Removes sources from the catalog, by ID or name (one or a list). The other sources keep their IDs. The extracted data and the PSF
        model follow on next use, keeping the fitted PSF.
        """
        self.sources_table = self.sources_table.drop(index=self._resolve_ids(src_ids))


    def ExtractSources(self, verbose=False, max_nan_fraction=None):
        '''
        Extracts what the simulation needs for every source of the catalog: its image box, an initial spectrum (from the PSF core) and the
        QC mask. It runs automatically whenever the catalog changes. Sources whose box has more than max_nan_fraction of invalid pixels
        (the edge of the valid field) are dropped from the catalog; None takes self.max_nan_fraction.
        '''
        if self.sources_table is None or len(self.sources_table) == 0:
            raise ValueError("There are no sources: run DetectSources() or AddSources() first.")
        max_nan_fraction = self.max_nan_fraction if max_nan_fraction is None else max_nan_fraction

        catalog = self.sources_table.reset_index()
        catalog = catalog[[c for c in catalog.columns if c != 'ID'] + ['ID']] # keep x_peak, y_peak as the first two columns

        srcs_image_data = ExtractSourceImages(self.cube_sparse, catalog, box_size=self.PSF_size, filter_sources=True, max_nan_fraction=max_nan_fraction, debug_draw=False)
        extracted_table = srcs_image_data["src_data"]

        kept    = set(extracted_table['ID'].tolist())
        dropped = [self._label(ID) for ID in catalog['ID'] if ID not in kept]
        if len(extracted_table) == 0:
            raise ValueError(f"All sources are too close to the edge of the valid field (more than {max_nan_fraction:.0%} of their {self.PSF_size}-pixel box is outside it).")

        # Initial guess for sources spectra, which doesn't account for overlaps or artifacts
        spectra_sparse, spectra_full = self.ExtractSpectraFromCore(extracted_table, self._fit_cube(), self.cube_full) # sparse: without the floor
        # These are the sources which are included in the model
        self.sources = SourcesData(
            table          = extracted_table,
            imgs_sparse    = srcs_image_data["src_images"],
            slices_local   = srcs_image_data["ROI_local"],
            slices_global  = srcs_image_data["ROI_global"],
            spectra_full   = spectra_full, # these spectra are initial guesses
            spectra_sparse = spectra_sparse,
        )
        self.N_src = len(self.sources)
        # The catalog keeps only the extracted sources, so that both describe the same set
        self.sources_table = self.sources.table.drop(columns='src_id').set_index('ID')
        # Simulated fields, background and disentangled spectra belong to the previous set of sources
        self._reset_simulation_products()

        if dropped:
            warnings.warn(f"Sources {dropped} are too close to the edge of the valid field and were removed from the catalog "
                          f"(more than {max_nan_fraction:.0%} of their {self.PSF_size}-pixel box is outside it).")

        if verbose:
            source_ids = self.sources_table.index.tolist()
            # Avoid cluttering the output with too many source IDs
            if len(source_ids) > 5:
                source_ids = source_ids[:5] + ['...']
                
            print(f"Extracted {self.N_src} source{'s' if self.N_src != 1 else ''}, IDs {source_ids}.")

        # The mask that mask out overexposed and underexposed pixels. If it fails, the sources are discarded too: otherwise the
        # object is left half-initialised (sources without a mask)
        try:
            self._compute_mask_full()
            
        except Exception:
            self.sources, self.N_src, self.mask_full = None, 0, None
            raise


    def _ensure_sources(self) -> SourcesData:
        """
        Makes the extracted sources (self.sources) match the catalog (self.sources_table), however the catalog was changed: through
        DetectSources / AddSources / DeleteSources, an assignment or an in-place edit. A new, deleted or moved source triggers a new
        extraction; a new name or weight is copied over.
        """
        if self.sources_table is None or len(self.sources_table) == 0:
            raise ValueError("There are no sources: run DetectSources() or AddSources() first.")
        self.sources_table = self.sources_table # re-validates in-place edits (unique IDs and names, missing columns)

        catalog = self._source_geometry(self.sources_table.reset_index())
        if self.sources is None or not self._same_geometry(catalog, self._source_geometry(self.sources.table)):
            self.ExtractSources(verbose=self.verbose)
        else:
            for column in ('name', 'weight', 'peak_value'):
                self.sources.table[column] = self.sources_table[column].to_numpy()
            if self.mask_full is None:
                self._compute_mask_full() # sources set without ExtractSources() (e.g. a state whose mask could not be recomputed)
        return self.sources


    def _reset_simulation_products(self) -> None:
        """ Forgets the simulated fields, the background and the disentangling status: they belong to another model or set of sources. """
        self.simulated_sparse  = None
        self.simulated_full    = None
        self.is_disentangled = False


    # ------------------------------------------------------------------------------------------------------------------------------------
    # PSF model
    # ------------------------------------------------------------------------------------------------------------------------------------
    def _load_calibrator(self, path: str | Path | None = None):
        """ Loads the calibrator bundle 'path'; with None, keeps the calibrator already loaded, or loads the one of a restored state
            (LoadState) or else the installed NFM bundle. """
        if path is None:
            if self.calibrator is not None:
                return self.calibrator
            path = self._calibrator_path if self._calibrator_path is not None else WEIGHTS_FOLDER / 'NFM_calibrator/NFM_calibrator_bundle.pth'
        self.calibrator = load_NFM_calibrator(path, device=self.device) # direct or factor, from the bundle
        self._calibrator_path = Path(path)
        return self.calibrator


    def _telemetry_value(self, column: str) -> Optional[float]:
        ''' A finite number of the reduced telemetry, None if absent '''
        telemetry = getattr(self, 'reduced_telemetry', None)
        if telemetry is None or column not in telemetry.columns or len(telemetry) == 0:
            return None
        try:
            value = float(telemetry[column].iloc[0])
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None


    @property
    def NGS_mag(self) -> Optional[float]:
        ''' J magnitude of the NGS from the IRLOS flux: 'NGS mag (from ph.)' as the calibrator sees it, else the one of the IRLOS images
            of the raw file ('NGS mag (from 2x2)', 0.16 mag brighter on the median of the STD stars); None if unknown '''
        mag = self._telemetry_value('NGS mag (from ph.)')
        return mag if mag is not None else self._telemetry_value('NGS mag (from 2x2)')


    def _faint_NGS_jitter(self) -> float:
        ''' The jitter [mas] of a faint NGS beyond what the calibrator learned (see FAINT_NGS_JITTER_REF): 0 within its training range or
            for an unknown magnitude '''
        mag, rate = self.NGS_mag, self._telemetry_value('frequency')
        floor = FAINT_NGS_MAG_FLOOR.get(int(round(rate)), FAINT_NGS_MAG_FLOOR_OTHER) if rate is not None else FAINT_NGS_MAG_FLOOR_OTHER
        if mag is None or mag <= floor:
            return 0.0
        return FAINT_NGS_JITTER_REF * float(np.sqrt(10 ** (0.4 * (mag - floor)) - 1))


    def _apply_faint_NGS_jitter(self) -> None:
        ''' Adds the faint-NGS jitter in quadrature to the jitter of the PSF model (at every λ node); records it in self.NGS_jitter '''
        self.NGS_jitter = 0.0
        names = self.PSF_model.get_param_names()
        name = 'J_ctrl' if 'J_ctrl' in names else 'J' if 'J' in names else None
        if not self.faint_NGS_jitter or name is None:
            return
        self.NGS_jitter = self._faint_NGS_jitter()
        if self.NGS_jitter > 0:
            with torch.no_grad():
                J = self.PSF_model.inputs_manager[name]
                self.PSF_model.inputs_manager[name] = torch.sqrt(J**2 + self.NGS_jitter**2)


    def InitSimulation(self, path_to_calibrator: str|Path|None = None) -> None:
        """
        Builds the PSF model for the current sources and sets it to the calibrator prediction from the OB telemetry.

        Every method that needs the model builds it on first use, so call this only to choose another calibrator bundle or to start again
        from the prediction: it discards the fitted parameters. When the sources change, the model is rebuilt automatically and keeps the
        fitted PSF (see _rebuild_PSF_model).

        path_to_calibrator: a calibrator bundle; None reuses the calibrator already loaded, or the one of a restored state (LoadState),
        or else loads the installed NFM bundle. The prediction is kept in PSF_prediction.
        """
        self._ensure_sources()
        self.NGS_jitter = 0.0 # set by _apply_faint_NGS_jitter for the physical model

        # The model config is also updated to simulate only sparse λs
        self.model_config['sources_science']['Wavelength'] = torch.tensor(self.λ_sparse, device=self.device, dtype=torch.float32) * 1e-9 #[m]
        self.model_config['NumberSources'] = len(self.sources)

        if not isinstance(self.model_config['telescope']['PupilAngle'], torch.Tensor):
            self.model_config['telescope']['PupilAngle'] = torch.tensor(self.model_config['telescope']['PupilAngle'], device=self.device)

        if self.model_type == 'tiptorch':
            self.AddSourcesToModelConfig()
            # The calibrator gives the initial guess of the PSF model parameters. It is loaded first: the PSF model is built in the jitter / wing
            # regime the calibrator was trained in (model_flags of the bundle), otherwise its predictions of that regime would be dropped
            self._load_calibrator(path_to_calibrator)
            flags = self.calibrator.model_flags

            self.PSF_model = PSFModelNFM(
                self.model_config,
                multiple_obs       = False,
                LO_NCPAs           = True,
                chrom_defocus      = flags['chrom_defocus'],
                anisotropic_jitter = flags['anisotropic_jitter'],
                wing_kernel        = flags['wing_kernel'],
                use_Moffat         = False,
                model_type         = 'physics-based',
                N_spline_nodes     = 5,
                Z_mode_max         = 9,
                device             = self.device,
                λ_min              = self.λ_full.min().item() * 1e-9, # [m]
                λ_max              = self.λ_full.max().item() * 1e-9, # [m]
                num_λ_slices       = len(self.λ_full)
            )
            _ = self.calibrator.check_compatibility(self.PSF_model)
            # Change PSF model parameters based on NN's predictions
            self.calibrator.calibrate(self.reduced_telemetry, self.PSF_model)
            # The calibrator has not learned the jitter of an NGS fainter than its training stars
            self._apply_faint_NGS_jitter()

            # Disable optimization of some variables
            self.PSF_model.inputs_manager.set_optimizable('bg_ctrl',  False)
            self.PSF_model.inputs_manager.set_optimizable('wind_dir', False)

        elif self.model_type == 'psfao':
            self.AddSourcesToModelConfig()
            # Initialize the PSF model
            self.PSF_model = PSFModelNFM(
                self.model_config,
                multiple_obs    = False,
                LO_NCPAs        = True,
                chrom_defocus   = False,
                model_type      = 'psfao',
                N_spline_nodes  = 5,
                Z_mode_max      = 9,
                device          = self.device,
                λ_min           = self.λ_full.min().item() * 1e-9, # [m]
                λ_max           = self.λ_full.max().item() * 1e-9, # [m]
                num_λ_slices    = len(self.λ_full)
            )
            self.PSF_model.inputs_manager.set_optimizable('bg_ctrl', False)

        elif self.model_type == 'moffat':
            self.PSF_model = MoffatPSFModelNFM(
                self.model_config,
                N_spline_nodes = 5,
                device         = self.device,
                λ_min          = self.λ_full.min().item() * 1e-9, # [m]
                λ_max          = self.λ_full.max().item() * 1e-9, # [m]
                num_λ_slices   = len(self.λ_full)
            )
            self.PSF_model.inputs_manager.set_optimizable('bg_ctrl',  False)

        elif self.model_type == 'gaussian':
            raise NotImplementedError("Gaussian PSF model is not implemented yet. Please use 'TipTorch' or 'Moffat' as the model type.")
        else:
            raise ValueError(f"Invalid model type: {self.model_type}. Supported types are: 'TipTorch', 'PSFAO', 'Moffat', 'Gaussian'.")

        self._update_flux_norm() # Update the flux normalization factor based on the initial guess for the PSF shape
        # The starting point of the fits, kept by SaveState
        self.PSF_prediction = self._tree_to(self.PSF_model.inputs_manager.to_dict(), 'cpu')

        self._model_sources = self._source_geometry(self.sources.table)
        self.fit_history = []
        self._reset_simulation_products()


    def _ensure_model(self):
        """ Builds the PSF model on first use and rebuilds it when the sources changed, keeping the fitted PSF. """
        self._ensure_sources()
        if self.PSF_model is None:
            self.InitSimulation()
        elif not self._same_geometry(self._model_sources, self._source_geometry(self.sources.table)):
            self._rebuild_PSF_model()
        return self.PSF_model


    def _rebuild_PSF_model(self) -> None:
        """
        Rebuilds the PSF model for a changed set of sources, keeping what was fitted. The shared parameters (r0, LO aberrations, jitter,
        the flux and crop-factor splines, ...) are copied from the old model; the per-source ones (astrometry, F_norm) are copied for the
        sources still there (same ID and position). A new source starts with no astrometric shift and the median F_norm of the kept
        sources; the source directions come from the new positions.
        """
        managers = getattr(self.PSF_model.inputs_manager, 'input_managers', {})
        if not {'shared', 'per_src'} <= set(managers):
            warnings.warn("The sources changed: the PSF model is rebuilt from the calibrator prediction, its parameters can't be mapped to the new sources.")
            self.InitSimulation()
            return

        old_sources = self._model_sources
        shared  = {name: managers['shared'].get_value(name).detach().clone() for name in managers['shared'].parameters}
        per_src = {name: managers['per_src'].get_value(name).detach().clone() for name in managers['per_src'].parameters
                   if name not in ('src_dirs_x', 'src_dirs_y')} # the directions follow the new positions
        fit_history    = list(self.fit_history)
        stamp_fraction = self.stamp_fraction_ctrl

        self.InitSimulation() # same calibrator, new sources

        new_managers = self.PSF_model.inputs_manager.input_managers
        not_kept = []
        # A fit can leave an entry squeezed (unstacking drops width-1 dimensions, e.g. F_norm [N, 1] -> [N]): the values are matched by
        # their number and take the layout of the new model
        for name, value in shared.items():
            if name in new_managers['shared'].parameters and new_managers['shared'].get_value(name).numel() == value.numel():
                new_value = new_managers['shared'].get_value(name)
                new_managers['shared'].parameters[name].value = value.to(new_value).reshape(new_value.shape)
            else:
                not_kept.append(name)

        # The sources of both models: same ID and same position
        old_rows = {int(ID): (i, x, y) for i, (ID, x, y) in enumerate(old_sources[['ID', 'x_peak', 'y_peak']].itertuples(index=False))}
        new_idx, old_idx, added = [], [], []
        for i, (ID, x, y) in enumerate(self.sources.table[['ID', 'x_peak', 'y_peak']].itertuples(index=False)):
            match = old_rows.get(int(ID))
            if match is not None and np.isclose(match[1], x) and np.isclose(match[2], y):
                new_idx.append(i)
                old_idx.append(match[0])
            else:
                added.append(i)

        for name, old_value in per_src.items():
            if name not in new_managers['per_src'].parameters:
                not_kept.append(name)
                continue
            value = new_managers['per_src'].get_value(name).detach().clone()
            old_value = old_value.to(value).reshape(old_value.shape[0], *value.shape[1:]) # one row per old source, new layout
            if new_idx:
                value[new_idx] = old_value[old_idx]
                if name == 'F_norm' and added:
                    value[added] = old_value[old_idx].median(dim=0).values
            new_managers['per_src'].parameters[name].value = value

        self.fit_history = fit_history
        self.stamp_fraction_ctrl = stamp_fraction if stamp_fraction is not None else self.stamp_fraction_ctrl
        if not_kept:
            warnings.warn(f"Parameters not carried over to the rebuilt PSF model (absent or of another shape): {not_kept}.")
        if self.verbose:
            state = 'fitted PSF' if fit_history else 'PSF'
            print(f"PSF model rebuilt for {self.N_src} sources: {state} kept, astrometry and photometry kept for {len(new_idx)}, "
                  f"{len(added)} new source{'s' if len(added) != 1 else ''} start{'s' if len(added) == 1 else ''} from the prediction.")


    def _compute_mask_full(self) -> torch.Tensor:
        ''' Full-cube QC mask (0 means a bad pixel, 1 means a good pixel): over-exposed and flickering peaks of the extracted sources and
            the Na gap at them, the bad voxels found in the whole cube when it was loaded and the detected hot pixels. Requires the
            extracted sources.

            Low-SNR peaks are not flagged: a low SNR is not a defect of the pixel, and a faint source is below the threshold in every
            channel, so flagging it down-weighted its best-measured pixel over the whole spectrum in the disentangling (SimulateField)
            and removed it from the profiles (DisplaySimulation). '''
        if self.sources is None:
            raise ValueError("Sources must be extracted before computing the mask: run ExtractSources() first.")

        anomaly_mask, overexposure_mask, _, Na_mask = self._detect_bad_exposures()
        bad_regions = anomaly_mask | overexposure_mask | Na_mask

        self.mask_full = (~self._mask_bad_peaks(bad_regions)).float()
        self._zero_bad_voxels(self.mask_full)
        return self.mask_full


    def _flux_normalization_terms(self, quasi_inf_PSF_size: int = 511) -> dict:
        """
        Flux normalization terms of the current PSF model at the spline nodes (at the simulated wavelengths without splines), from the PSF
        on the axis and centred on its stamp, i.e. ignoring the field variability and the sub-pixel shifts of the sources:

        - 'core_fraction':  fraction of the flux of the stamp PSF (unit sum over the stamp) in the (2r+1)x(2r+1) box around its central
                            pixel, the box over which ExtractSpectraFromCore averages the spectra of the sources (r = flux_core_radius);
        - 'stamp_fraction': the least-squares coefficient of the stamp PSF that fits a source of unit flux over an infinite radius (the
                            quasi-infinite PSF inside the stamp). Multiplying the stamp PSF by it normalizes the PSF to unit total flux:
                            disentangling against such PSFs gives the total fluxes of the sources. It is the fraction of the flux inside
                            the stamp, up to the difference between the PSF simulated on the stamp and the crop of the quasi-infinite one.
        """
        with torch.no_grad():
            model = self.PSF_model
            N     = model.model.N_pix
            # The same parity as the stamp: both PSFs are then centred on their pixel size // 2
            big = quasi_inf_PSF_size - (1 - N % 2)

            if model.use_splines:
                λ_current = model.λ_sim.clone()
                model.SetWavelengths(model.λ_ctrl) # instead of anchor λs, evaluate at spline nodes

            # Source 0 on the axis and centred: its direction and astrometric shift are zeroed meanwhile
            zeroed = [name for name in ('src_dirs_x', 'src_dirs_y', 'dx_ctrl', 'dy_ctrl', 'dx', 'dy') if name in model.get_param_names()]
            backup = {name: model.inputs_manager[name].clone() for name in zeroed}
            try:
                for name in zeroed:
                    model.inputs_manager[name] = backup[name] * 0.0
                PSF_stamp = model.forward(src_ids=0)
                model.SetImageSize(big) # quasi-infinite PSF image to compute how much flux is lost while cropping
                PSF_big = model.forward(src_ids=0)
            finally:
                model.SetImageSize(N)
                for name, value in backup.items():
                    model.inputs_manager[name] = value
                if model.use_splines:
                    model.SetWavelengths(λ_current) # switch back to the original wavelengths

            PSF_stamp = PSF_stamp / PSF_stamp.sum(dim=(-2, -1), keepdim=True) # unit sum over the stamp
            PSF_big   = PSF_big   / PSF_big.sum(dim=(-2, -1), keepdim=True)   # unit sum over a quasi-infinite radius
            c, h, r   = big // 2, N // 2, self.flux_core_radius
            PSF_crop  = PSF_big[..., c - h:c - h + N, c - h:c - h + N]       # the unit-flux PSF inside the stamp

            core_fraction  = PSF_stamp[..., h - r:h + r + 1, h - r:h + r + 1].sum(dim=(-2, -1))
            stamp_fraction = (PSF_stamp * PSF_crop).sum(dim=(-2, -1)) / PSF_stamp.pow(2).sum(dim=(-2, -1))

        torch.cuda.empty_cache()
        return {'core_fraction': core_fraction.squeeze(), 'stamp_fraction': stamp_fraction.squeeze()}


    def _compute_flux_crop_factor(self, quasi_inf_PSF_size: int = 511) -> None:
        """
        Chromatic flux normalization factors of the model, from the on-axis PSF (_flux_normalization_terms):

        - F_norm_λ, used to render the sources from their core spectra: a source whose stamp PSF (unit sum over the stamp) has the
          amplitude A has the core average A * core_fraction / N_core, so A = N_core / core_fraction * (core average). F and F_norm, fitted,
          absorb what remains of the mismatch between the model and the data;
        - stamp_fraction_ctrl, which normalizes the stamp PSFs to unit total flux for the disentangling (see _unit_flux_factor).
        """
        terms = self._flux_normalization_terms(quasi_inf_PSF_size)
        PSF_norm_factor = self.N_core_pixels / terms['core_fraction']
        self.stamp_fraction_ctrl = terms['stamp_fraction'].clone()

        if self.PSF_model.use_splines:
            self.PSF_model.inputs_manager['F_norm_λ_ctrl'] = PSF_norm_factor.clone() # store it, we'll need it later when simulating full spectrum
        else:
            self.PSF_model.inputs_manager['F_norm_λ'] = PSF_norm_factor.unsqueeze(0).clone() # we'll need it later when simulating full spectrum


    def _unit_flux_factor(self, full: bool) -> torch.Tensor:
        """
        Per wavelength, the factor that turns the raw PSFs of the model (unit sum over the stamp, times F) into PSFs of unit flux over an
        infinite radius: stamp_fraction / F, at the sparse (full=False) or full-spectrum wavelengths, [N_λ] on the model device.
        The fluxes disentangled against such PSFs are the total fluxes of the sources. On-axis, see _flux_normalization_terms.
        """
        model = self.PSF_model
        if self.stamp_fraction_ctrl is None:
            self.stamp_fraction_ctrl = self._flux_normalization_terms()['stamp_fraction']
        if not model.use_splines:
            if full:
                raise NotImplementedError("The full-spectrum flux normalization needs a PSF model with spline-based chromatic parameters.")
            return (self.stamp_fraction_ctrl / model.inputs_manager['F']).flatten()

        λ_normed = model.λ_full_normed if full else model.λ_sim_normed
        stamp_fraction = model.evaluate_splines(self.stamp_fraction_ctrl.to(model.device), λ_normed).flatten()
        F = model.evaluate_splines(model.inputs_manager['F_ctrl'], λ_normed).flatten()
        return stamp_fraction / F


    @torch.no_grad()
    def _update_flux_norm(self) -> None:
        # # Since there is no calibration step involved when using purely empirical PSF models, the flux normalization can be quite far from optimum
        # # when optimization starts, which can lead to very high initial loss values and unstable optimization. To mitigate this issue, we can update
        # # the initial flux normalization factor based on the crop factor
        # if self.model_type in ('moffat', 'gaussian', 'psfao'):
        #     PSF_norm_factor_old = self.PSF_model.inputs_manager['F_norm_λ_ctrl'].clone()
        #     self._compute_flux_crop_factor() # update the core flux normalization factor based on the current PSF morphology
        #     PSF_norm_factor_new = self.PSF_model.inputs_manager['F_norm_λ_ctrl'].clone()
        #     # Compute the updated normalization factors
        #     F_norm_correction = (PSF_norm_factor_new / PSF_norm_factor_old).mean().item()
        #     self.PSF_model.inputs_manager['F_norm'] /= F_norm_correction
        # # Since for physical modelling, a data-driven calibrator gices already good-enough initial flux normalization, we can skip that step
        # else:
        self._compute_flux_crop_factor() # update the core flux normalization factor based on the current PSF morphology

        # Since F_ctrl is the parameter that directly controls the overall flux normalization in the model, we can use its mean value to correct
        # for per-source flux normalization. This is a rather empirical correction
        F_mean_correction = self.PSF_model.inputs_manager['F_ctrl'].mean().item() # Same for all PSFs
        self.PSF_model.inputs_manager['F_ctrl'] /= F_mean_correction
        self.PSF_model.inputs_manager['F_norm'] *= F_mean_correction


    @staticmethod
    def _valid_loss_weights(loss_weights) -> dict:
        ''' The loss_weights of FitPSFModel as a dict {term: weight}, with the terms and the values checked '''
        if loss_weights is None:
            return {}
        if not isinstance(loss_weights, dict):
            raise TypeError(f"loss_weights must be a dict {{term: weight}}, e.g. {{'positive': 0.5}}, not {type(loss_weights).__name__}.")
        unknown = set(loss_weights) - set(LOSS_WEIGHT_TERMS)
        if unknown:
            raise ValueError(f"Unknown loss term(s) {sorted(unknown)}: use {list(LOSS_WEIGHT_TERMS)}.")
        valid = {}
        for term, weight in loss_weights.items():
            if isinstance(weight, bool) or not isinstance(weight, (int, float, np.integer, np.floating)) or not np.isfinite(weight) or weight < 0:
                raise ValueError(f"The weight of '{term}' must be a finite number >= 0, got {weight!r}.")
            valid[term] = float(weight)
        return valid


    def _valid_λ_weights(self, λ_weights) -> Optional[list]:
        ''' λ_weights of FitPSFModel as one weight per sparse wavelength (ob.λ_sparse), None if uniform '''
        if λ_weights is None:
            return None
        λ_sparse = np.ravel(self.λ_sparse).astype(float)
        if isinstance(λ_weights, dict): # {wavelength [nm]: weight}, matched to the nearest sparse wavelength; the others keep 1
            weights, tolerance = np.ones(len(λ_sparse)), np.diff(λ_sparse).min() / 2
            for λ, weight in λ_weights.items():
                nearest = int(np.abs(λ_sparse - float(λ)).argmin())
                if abs(λ_sparse[nearest] - float(λ)) > tolerance:
                    raise ValueError(f"λ_weights: no sparse wavelength near {λ} nm (ob.λ_sparse: {np.round(λ_sparse).astype(int).tolist()} nm).")
                weights[nearest] = weight
        else:
            weights = np.asarray(λ_weights, dtype=float).ravel()
            if len(weights) != len(λ_sparse):
                raise ValueError(f"λ_weights needs one weight per sparse wavelength ({len(λ_sparse)}: {np.round(λ_sparse).astype(int).tolist()} nm) "
                                 f"or a dict {{nm: weight}}, got {len(weights)}.")
        if not np.all(np.isfinite(weights)) or (weights < 0).any() or not (weights > 0).any():
            raise ValueError(f"λ_weights must be finite, >= 0 and not all 0, got {weights.tolist()}.")
        return weights.tolist()


    def _control_radius(self) -> torch.Tensor:
        ''' The AO control radius λ / (2 DM pitch) at the sparse wavelengths, [N_wvl] in pixels '''
        pitch = float(torch.as_tensor(self.model_config['DM']['DmPitchs']).flatten()[0])                   # [m]
        pixel_scale = float(torch.as_tensor(self.model_config['sensor_science']['PixelScale']).flatten()[0]) # [mas/pix]
        λ = torch.as_tensor(np.ravel(self.λ_sparse), dtype=torch.float32, device=self.device) * 1e-9         # [m]
        return λ / (2 * pitch) * rad2mas / pixel_scale


    def _AO_region_map(self, subset: SourcesSubset, AO_weight: float) -> torch.Tensor:
        ''' [N_wvl, H, W] weight AO_weight in the AO-corrected region of the fitted sources (0.25 r_c < r < r_c), 1 elsewhere, mean 1 '''
        H, W = self.cube_sparse.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(H, device=self.device, dtype=torch.float32),
                                torch.arange(W, device=self.device, dtype=torch.float32), indexing='ij')
        
        table = self.sources.table.iloc[list(subset.ids)]
        r = torch.stack([torch.hypot(xx - x, yy - y) for x, y in zip(table['x_peak'], table['y_peak'])]).amin(dim=0) # to the nearest
        ρ = r.unsqueeze(0) / self._control_radius().view(-1, 1, 1)
        weights = 1.0 + (AO_weight - 1.0) * ((ρ > 0.25) & (ρ < 1.0)).float()
        
        return weights / weights.mean()


    def _compute_fitting_weights(self, loss_weights: Optional[dict] = None, λ_weights=None, AO_weight: float = 1.0) -> FitWeights:
        ''' The weights of the fit loss (see FitWeights); loss_weights ({term: weight}) replaces the default weights of these terms,
            λ_weights and AO_weight as in FitPSFModel '''
        # Compute loss weighting factors per source based on total flux per source
        src_fluxes  = torch.tensor(self.sources.table['peak_value'].to_numpy(), device=self.device, dtype=torch.float32)
        src_weights = torch.tensor(self.sources.table['weight'].to_numpy(),     device=self.device, dtype=torch.float32)

        # Compute chromatic loss weighting factors per source based on its spectrum
        w_spectral  = self.sources.spectra_sparse.amax(dim=-1, keepdim=True) / self.sources.spectra_sparse
        w_spectral /= w_spectral.mean(dim=0, keepdim=True) # normalize to the mean to avoid changing the overall loss scale
        w_spectral  = torch.clamp(w_spectral, min=0.2, max=2.0) # limit the loss influence of certain wavelengths
        w_spectral  = w_spectral.view(len(self.sources), self.N_wvl, 1, 1)
        w_spectral  = w_spectral * 0.0 + 1.0 # For now, use uniform spectral weighting

        # ---------- Source selection for fitting ----------
        # Exclude sources with negligible weights; pre-select into a SourcesSubset so
        # simulate_sparse can use its fields directly without re-indexing every call.
        fit_ids = torch.where(src_weights > 1e-6)[0].tolist()
        fit_subset = self.sources.select(fit_ids if len(fit_ids) < len(self.sources) else None)

        fit_fluxes   = src_fluxes [fit_subset.ids]
        fit_weights  = src_weights[fit_subset.ids]
        fit_spectral = w_spectral [fit_subset.ids]
        fit_weights_normalized = fit_weights / fit_weights.sum() * len(fit_weights)  # Sum to N_sources

        fit_relative = torch.clamp(fit_fluxes / fit_fluxes.max().item(), min=0.1, max=1.0) * fit_weights
        # Weighted mean normalisation so loss stays within ~10⁰-10¹ range
        w_total = fit_relative.sum() / (fit_fluxes * fit_relative).sum()

        λ_weights = self._valid_λ_weights(λ_weights)
        if λ_weights is not None: # normalized to mean 1 over the wavelengths
            λ_w = torch.tensor(λ_weights, device=self.device, dtype=torch.float32)
            fit_spectral = fit_spectral * (λ_w / λ_w.mean()).view(1, -1, 1, 1)

        AO_weight = self._valid_AO_weight(AO_weight)
        weights = FitWeights(
            subset     = fit_subset,
            per_src    = fit_weights_normalized, #fit_weights,
            spectral   = fit_spectral,
            total      = w_total,
            LO         = 1e-7   if not self.suppress_LO_flag   else 1e3,
            phase_bump = 1.5e-4 if not self.suppress_bump_flag else 1e3,
        )
        weights = replace(weights, **self._valid_loss_weights(loss_weights))
        # Set after construction (and after replace, which only copies fields): works with a FitWeights class defined before the 'pixel'
        # field existed, as IPython's autoreload keeps it in a running kernel
        weights.pixel = self._AO_region_map(fit_subset, AO_weight) if AO_weight != 1.0 else None
        return weights


    @staticmethod
    def _valid_AO_weight(AO_weight) -> float:
        if isinstance(AO_weight, bool) or not isinstance(AO_weight, (int, float, np.integer, np.floating)) or not np.isfinite(AO_weight) or AO_weight < 0:
            raise ValueError(f"AO_weight must be a finite number >= 0 (1 = uniform), got {AO_weight!r}.")
        return float(AO_weight)

    
    def simulate_sparse(self, x=None, src_subset: Optional[SourcesSubset]=None, return_PSFs=False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Simulates the full-field PSF canvas for the given source subset (all sources by default).
        Accepts a pre-built SourcesSubset so spectra and ROI lists are already indexed,
        avoiding per-call list comprehensions in the fitting hot-path.

        Returns the field [N_wvl, H, W], the raw PSFs [N, N_wvl, N_pix, N_pix] (None unless return_PSFs) and the flux normalization
        [N, N_wvl]. Without gradients (torch.no_grad) the sources are simulated in batches that fit in memory_limit. With gradients
        they are simulated in one call, whose memory grows with N_sources x N_wavelengths: the graph of the field cannot be kept
        batch by batch. For a loss of the field with its gradient within the memory limit, see BatchedField.loss (as FitPSFModel).
        x: the stacked parameter vector of the model, which then holds these parameters; None = its current parameters.
        """
        return BatchedField(self, src_subset).render(x, return_PSFs)


    def _simulate_spectral_range(
        self,
        λ_min        = None,
        λ_max        = None,
        src_ids      = None,
        λ_batch_size = None,
        sequential   = True,
        verbose      = False,
        force_cpu    = True,
        λ_stride     = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Raw PSFs of the model over [λ_min, λ_max] of the full spectrum (metres, None = the respective end), as
        PSFModelNFM.SimulateSpectralRange: every slice simulated for λ_stride = 1, one slice in λ_stride simulated and the others interpolated
        otherwise (SimulateSpectralRangeInterpolated). λ_stride and λ_batch_size default to the ones of the observation. The model's inputs
        are used as they are. Returns the PSFs [N_src_sim, N_λ_range, N_pix, N_pix] and the wavelengths [N_λ_range].

        The sources and slices simulated per call of the model are reduced when the request (λ_batch_size slices of one source for
        sequential, of all the sources otherwise) does not fit in memory_limit: same PSFs, in smaller batches (plan_spectral_batches).
        """
        λ_batch_size = self.λ_batch_size if λ_batch_size is None else λ_batch_size
        kwargs = dict(
            λ_min        = λ_min,
            λ_max        = λ_max,
            src_ids      = src_ids,
            λ_batch_size = λ_batch_size,
            sequential   = sequential,
            verbose      = verbose,
            force_cpu    = force_cpu,
        )
        if isinstance(self.PSF_model, PSFModelNFM):
            N_sim  = self.N_src if src_ids is None else np.size(src_ids)
            λ_full = self.PSF_model.λ_full
            N_λ    = int(((λ_full >= (-np.inf if λ_min is None else λ_min)) & (λ_full <= (np.inf if λ_max is None else λ_max))).sum())
            # On the device, the simulated PSFs and a scaled copy of them (float32) take from the memory of the simulation
            on_device = 0 if force_cpu else 2 * N_sim * N_λ * self.PSF_size**2 * 4
            kwargs.update(plan_spectral_batches(self, N_sim, λ_batch_size, sequential, on_device))

        λ_stride = self._resolve_λ_stride(λ_stride)
        if λ_stride > 1:
            return self.PSF_model.SimulateSpectralRangeInterpolated(λ_stride=λ_stride, **kwargs)
        return self.PSF_model.SimulateSpectralRange(**kwargs)


    @torch.no_grad()
    def simulate_full(
        self,
        src_subset: Optional[SourcesSubset] = None,
        return_PSFs  = False,
        λ_batch_size = None,
        force_cpu    = True,
        verbose      = False,
        λ_stride     = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Does the same as simulate_sparse but for the full MUSE NFM spectrum (simulate_range over all of it). This is more memory-intensive
        and slower, so it's not used in the fitting hot-path. Also, when spectra disentangling is enabled for the full spectrum, this
        function isn't used, too. λ_stride: see the λ_stride property (None = self.λ_stride).
        """
        return self.simulate_range(src_subset=src_subset, return_PSFs=return_PSFs, λ_batch_size=λ_batch_size, force_cpu=force_cpu,
                                   verbose=verbose, λ_stride=λ_stride)[:3]


    @torch.no_grad()
    def simulate_range(
        self,
        λ_min        = None,
        λ_max        = None,
        src_subset: Optional[SourcesSubset] = None,
        return_PSFs  = False,
        sequential   = True,
        λ_batch_size = None,
        force_cpu    = True,
        verbose      = False,
        λ_stride     = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Simulate the field over a spectral sub-range of the full MUSE NFM spectrum.
        Mirrors simulate_full but delegates to PSFModelNFM.SimulateSpectralRange(Interpolated)
        so only the requested wavelength slice is computed. With λ_stride > 1 the sub-range
        is the corresponding part of the full-spectrum simulation (the same simulated slices).

        Parameters
        ----------
        λ_min, λ_max : float or None
            Wavelength bounds in the same units as PSF_model.λ_full (metres).
            None falls back to the respective end of the full spectrum.
        src_subset : SourcesSubset or None
            Sources to simulate. None selects all sources.
        return_PSFs : bool
            If True, the raw (un-scaled) PSF cube is included in the return tuple.
        sequential : bool
            Passed to SimulateSpectralRange. True = one source per forward call
            (lower VRAM); False = all sources in one call per λ-batch (faster).
        λ_batch_size : int or None
            Wavelength slices per forward pass. Defaults to self.λ_batch_size.
        force_cpu : bool
            Keep output tensors on CPU to avoid VRAM overflow.
        verbose : bool
            Show a progress bar over wavelength batches.
        λ_stride : int or None
            See the λ_stride property. Defaults to self.λ_stride.

        Returns
        -------
        simulated_range  : torch.Tensor [N_λ_range, H, W]
        PSFs_range       : torch.Tensor [N_src_sim, N_λ_range, N_pix, N_pix] or None
        flux_normalization : torch.Tensor [N_src_sim, N_λ_range]
        λ_range          : torch.Tensor [N_λ_range]  - wavelengths that were simulated
        """
        if src_subset is None:
            src_subset = self.sources.select(None)

        all_selected = len(src_subset.ids) == self.N_src

        PSFs_range, λ_range = self._simulate_spectral_range(
            λ_min        = λ_min,
            λ_max        = λ_max,
            src_ids      = None if all_selected else src_subset.ids,
            λ_batch_size = λ_batch_size,
            sequential   = sequential,
            verbose      = verbose,
            force_cpu    = force_cpu,
            λ_stride     = λ_stride,
        )

        target_device = 'cpu' if force_cpu else self.device
        N_λ_range     = len(λ_range)

        # Evaluate the chromatic PSF normalisation factor at the simulated sub-range wavelengths.
        # The spline (F_norm_λ_ctrl, λ_ctrl_norm) lives on self.device, so we must evaluate there
        # and only afterwards move the result to target_device.
        λ_range_normed        = self.PSF_model.norm_wvl(λ_range.to(self.PSF_model.device))
        PSF_norm_factor_range = self.PSF_model.evaluate_splines(
            self.PSF_model.inputs_manager['F_norm_λ_ctrl'], λ_range_normed
        ).to(target_device)

        F_norm_raw = self.PSF_model.inputs_manager['F_norm'] if all_selected else self.PSF_model.inputs_manager['F_norm'][src_subset.ids]
        F_norm     = F_norm_raw.to(target_device)
        flux_normalization = F_norm.view(-1, 1) * PSF_norm_factor_range  # [N_src_sim, N_λ_range]

        # Slice the source spectra to the same wavelength sub-range
        wvl_mask    = (self.PSF_model.λ_full >= λ_range[0]) & (self.PSF_model.λ_full <= λ_range[-1])
        spectra_range = src_subset.spectra_full[:, wvl_mask.to(src_subset.spectra_full.device)].to(target_device)  # [N_src_sim, N_λ_range]

        PSFs_ = PSFs_range * (flux_normalization * spectra_range).view(-1, N_λ_range, 1, 1)

        # Build a zero canvas matching the sub-range spectral depth
        canvas = torch.zeros((N_λ_range, *self.cube_full.shape[-2:]), device=target_device)
        simulated_range = add_ROIs(canvas, PSFs_, src_subset.slices_local, src_subset.slices_global)

        if not return_PSFs:
            return simulated_range, None, flux_normalization, λ_range

        return simulated_range, PSFs_range, flux_normalization, λ_range

    # TODO: FIX WEIGHTING per sample
    def _loss_PSF(self, PSF_data: torch.Tensor, PSF_pred: torch.Tensor, fit_weights: FitWeights):
        diff = PSF_data - PSF_pred
        # Spectral and source weights [N_fit, N_wvl, 1, 1]. Every source's weight multiplies the residuals of the whole field (not the
        # pixels of that source), so the mean over the sources of the weighted residuals of the field is taken on the weights alone:
        # their mean square per wavelength for the squared terms, their mean for the absolute one. The same loss as with one weighted
        # copy of the field per fitted source, without the N_fit copies.
        weights = fit_weights.spectral * fit_weights.per_src.view(-1, 1, 1, 1)
        w_squared = weights.pow(2).mean(dim=0) # [N_wvl, 1, 1]
        w_abs     = weights.abs().mean(dim=0)
        pixel = getattr(fit_weights, 'pixel', None) # pixel (AO-region) weights; absent from a FitWeights class older than the field (autoreload)
        residuals = diff if pixel is None else diff * pixel
        MSE_loss = (residuals.pow(2) * w_squared).mean() * fit_weights.MSE
        MAE_loss = (residuals.abs()  * w_abs).mean()     * fit_weights.MAE

        # Logarithmic loss: measures relative errors in log-space, making it naturally scale-invariant
        # and more sensitive to PSF wing structure where MSE/MAE have little influence.
        # eps is adaptive to the data peak to keep both arguments strictly positive at all flux levels.
        eps = PSF_data.detach().amax().clamp(min=1e-10) * 1e-5
        log_diff = torch.log(PSF_data.clamp(min=eps)) - torch.log(PSF_pred.clamp(min=eps))
        log_residuals = log_diff if pixel is None else log_diff * pixel
        log_loss = (log_residuals.pow(2) * w_squared).mean() * fit_weights.log

        # Since x input in simulate_sparse() updates the values inside the PSF_model (including F_norm), they now can be used directly here
        F_penalty = (self.PSF_model.inputs_manager['F_ctrl'] - 1.0).abs().mean()
        # Soft non-negativity penalty: penalize when residuals (data - model) are negative to prevent ouversubtracting simulated PSFs
        force_positive_diff = torch.nn.functional.relu(-diff).mean()
        return (MSE_loss + MAE_loss + log_loss) * fit_weights.total + F_penalty * fit_weights.unit_flux + force_positive_diff * fit_weights.positive


    def _loss_LO(self, fit_weights: FitWeights):
        ''' Loss function term focus on values of LO aberrations coefficients '''
        if 'LO_coefs' not in self.PSF_model.get_param_names():
            return torch.zeros((), device=self.cube_sparse.device, dtype=self.cube_sparse.dtype)

        # L2 regularization on all LO coefficients
        LO_loss = self.PSF_model.inputs_manager['LO_coefs'].pow(2).sum(-1).mean() * fit_weights.LO
        # Constraint to enforce first element of LO_coefs to be positive
        phase_bump_positive = self.force_positive_coef(self.PSF_model.inputs_manager['LO_coefs'][:, 0]) * fit_weights.phase_bump
        # Force defocus to be positive to mitigate sign ambiguity
        # Defocus is index 1 of the composite LO basis [bump, defocus, astig, ...] (index 2, astigmatism, was penalized until 2026-10-20)
        first_defocus_penalty = self.force_positive_coef(self.PSF_model.inputs_manager['LO_coefs'][:, 1]) * fit_weights.LO  #NOTE: won't work with the chromatic defocus
        # Final composite loss
        return LO_loss + phase_bump_positive + first_defocus_penalty


    def _calibrator_output_mask(self, calibrator: NFMCalibrator, tuned_params):
        if tuned_params is None:
            return torch.ones(
                calibrator.outputs_transformer.get_stacked_size(),
                dtype=torch.bool,
                device=self.device,
            )

        if isinstance(tuned_params, str):
            tuned_params = [tuned_params]

        unknown = [k for k in tuned_params if k not in calibrator.outputs_transformer.slices]
        if unknown:
            available = list(calibrator.outputs_transformer.slices.keys())
            raise KeyError(f"Unknown calibrator output(s): {unknown}. Available outputs: {available}")

        mask = torch.zeros(
            calibrator.outputs_transformer.get_stacked_size(),
            dtype=torch.bool,
            device=self.device,
        )
        for key in tuned_params:
            mask[calibrator.outputs_transformer.slices[key]] = True
        return mask


    def _calibrator_prediction_to_PSF_inputs(self, calibrator: NFMCalibrator, x_stacked: torch.Tensor) -> dict:
        x_dict = calibrator.outputs_transformer.unstack(x_stacked)

        if 'LO_coefs' in x_dict:
            coefs = x_dict['LO_coefs']
            phase_bump = torch.zeros(coefs.shape[0], 1, device=coefs.device, dtype=coefs.dtype)
            x_dict['LO_coefs'] = torch.cat([phase_bump, coefs], dim=-1)

        x_dict = calibrator._adapt_to_PSF_model(x_dict, self.PSF_model)
        psf_inputs = self.PSF_model.inputs_manager.to_dict()
        psf_inputs.update({k: v for k, v in x_dict.items() if k in psf_inputs})
        return psf_inputs


    def _simulate_sparse_from_calibrator(
        self,
        x_stacked: torch.Tensor,
        calibrator: NFMCalibrator,
        src_subset: Optional[SourcesSubset],
    ) -> torch.Tensor:
        """ The sparse field for the calibrator outputs x_stacked: as simulate_sparse, in one call with their graph when gradients are on """
        to_inputs = lambda x: self._calibrator_prediction_to_PSF_inputs(calibrator, x)
        return BatchedField(self, src_subset, to_inputs=to_inputs).render(x_stacked)[0]


    def FineTuneCalibrator(
        self,
        tuned_params=('F_ctrl', 'dn', 'J_ctrl', 'LO_coefs'),
        num_epochs=30,
        lr=1e-4,
        patience=8,
        weight_decay=1e-4,
        output_path=None,
        prediction_anchor=5.0,
        weight_anchor=1e-4,
        regularization_looseness=1.0,
        grad_clip=0.5,
        calibrator_path=None,
        restore_best=True,
        verbose=True,
        loss_weights=None,
        λ_weights=None,
        AO_weight=1.0,
        N_src_per_batch=None,
    ):
        """
        Fine-tune the NFM calibrator NN directly on this science observation.

        The loss is computed through the normal OB rendering path: all selected
        sources are drawn into the shared field canvas, so overlaps, off-axis
        source positions, and different source fluxes are preserved. Untuned
        calibrator outputs are clamped to the frozen reference prediction, while
        the tuned network is regularized toward its starting weights.

        Increase ''regularization_looseness'' above 1 to let the NN move farther
        from its initial predictions, or set ''prediction_anchor'' /
        ''weight_anchor'' directly for finer control. ''loss_weights'', ''λ_weights''
        and ''AO_weight'' weight the loss as in FitPSFModel. ''N_src_per_batch'': the sources simulated at a time, as in FitPSFModel
        (None: as many as fit in memory_limit).
        """
        if self.model_type != 'tiptorch':
            raise ValueError("Calibrator fine-tuning is only available for model_type='TipTorch'.")
        self._ensure_model()

        if self.calibrator is None or calibrator_path is not None:
            self._load_calibrator(calibrator_path)
            _ = self.calibrator.check_compatibility(self.PSF_model)

        # The fine-tuning decodes the network outputs with the outputs transformer (_calibrator_prediction_to_PSF_inputs): the direct layout. The
        # outputs of a factor network are corrections to telemetry-derived priors (FactorParameterization), which this path does not apply
        if self.calibrator.bundle_type != 'direct':
            raise ValueError(f"FineTuneCalibrator supports the direct calibrator only, the loaded one is '{self.calibrator.bundle_type}' "
                             f"({self.calibrator.checkpoint_path.name})")

        calibrator = self.calibrator
        calibrator.net.train()

        if regularization_looseness <= 0:
            raise ValueError("regularization_looseness must be positive.")
        effective_prediction_anchor = prediction_anchor / regularization_looseness
        effective_weight_anchor = weight_anchor / regularization_looseness

        tel = calibrator.prepare_telemetry(self.reduced_telemetry)
        tuned_mask = self._calibrator_output_mask(calibrator, tuned_params).unsqueeze(0)
        fixed_mask = ~tuned_mask.squeeze(0)
        fit_weights = self._compute_fitting_weights(loss_weights, λ_weights, AO_weight)
        # The field for the network outputs, in batches of sources when they do not fit in memory at once (the same loss and gradients)
        batched = BatchedField(self, fit_weights.subset, to_inputs=lambda x: self._calibrator_prediction_to_PSF_inputs(calibrator, x),
                               N_src_per_batch=N_src_per_batch, verbose=verbose)

        with torch.no_grad():
            x_ref = calibrator.net(tel).detach()
        ref_state = {name: p.detach().clone() for name, p in calibrator.net.named_parameters()}

        optimizer = torch.optim.AdamW(calibrator.net.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=max(1, patience // 2), min_lr=1e-7
        )

        best_loss = float('inf')
        best_state = deepcopy(calibrator.net.state_dict())
        bad_epochs = 0
        history = []

        for epoch in range(num_epochs):
            optimizer.zero_grad(set_to_none=True)
            x_tuned = calibrator.net(tel)
            x_combined = torch.where(tuned_mask, x_tuned, x_ref)
            data_loss = batched.loss(x_combined, lambda field: self.loss(field, fit_weights))
            anchor_loss = torch.zeros((), device=self.device, dtype=data_loss.dtype)
            if fixed_mask.any():
                anchor_loss = (x_tuned[:, fixed_mask] - x_ref[:, fixed_mask]).pow(2).mean()

            drift_loss = torch.zeros((), device=self.device, dtype=data_loss.dtype)
            drift_count = 0
            for name, param in calibrator.net.named_parameters():
                drift_loss = drift_loss + (param - ref_state[name]).pow(2).mean()
                drift_count += 1
            drift_loss = drift_loss / max(drift_count, 1)

            loss = data_loss + effective_prediction_anchor * anchor_loss + effective_weight_anchor * drift_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite calibrator fine-tuning loss at epoch {epoch + 1}.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(calibrator.net.parameters(), max_norm=grad_clip)
            optimizer.step()
            with torch.no_grad():
                self.PSF_model.update_manager_params(
                    self._calibrator_prediction_to_PSF_inputs(calibrator, x_combined.detach())
                )

            loss_value = float(loss.detach().cpu())
            data_value = float(data_loss.detach().cpu())
            history.append({
                'epoch': epoch + 1,
                'loss': loss_value,
                'data_loss': data_value,
                'anchor_loss': float(anchor_loss.detach().cpu()),
                'weight_drift_loss': float(drift_loss.detach().cpu()),
                'prediction_anchor': effective_prediction_anchor,
                'weight_anchor': effective_weight_anchor,
                'lr': optimizer.param_groups[0]['lr'],
            })

            scheduler.step(loss_value)
            is_best = loss_value < best_loss
            if is_best:
                best_loss = loss_value
                best_state = deepcopy(calibrator.net.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

            if verbose:
                print(
                    f"Calibrator tune {epoch + 1:03d}/{num_epochs} | "
                    f"loss={loss_value:.4f} data={data_value:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}" + (" *" if is_best else "")
                )

            del x_tuned, x_combined, data_loss, anchor_loss, drift_loss, loss
            if bad_epochs >= patience:
                if verbose:
                    print(f"Early stopping calibrator fine-tuning at epoch {epoch + 1}.")
                break

        if restore_best and best_state is not None:
            calibrator.net.load_state_dict(best_state)

        calibrator.net.eval()
        
        with torch.no_grad():
            x_best = calibrator.net(tel)
            x_best = torch.where(tuned_mask, x_best, x_ref)
            x_best_dict = self._calibrator_prediction_to_PSF_inputs(calibrator, x_best)
            self.PSF_model.update_manager_params(x_best_dict)
            self.NGS_jitter = 0.0 # the tuned prediction replaces the corrected one
            
            _ = self.simulate_sparse() # in batches of sources (no gradients here)
            self._update_flux_norm()

        if output_path is None:
            stem = Path(self.cube_path).stem.replace(' ', '_')
            output_path = WEIGHTS_FOLDER / 'NFM_calibrator' / f'{stem}_science_tuned_bundle.pth'

        saved_path = calibrator.save(
            output_path,
            source='MUSEObservation.FineTuneCalibrator',
            tuned_params=list(tuned_params) if tuned_params is not None and not isinstance(tuned_params, str) else tuned_params,
            num_epochs=len(history),
            best_loss=best_loss,
            prediction_anchor=prediction_anchor,
            weight_anchor=weight_anchor,
            regularization_looseness=regularization_looseness,
            effective_prediction_anchor=effective_prediction_anchor,
            effective_weight_anchor=effective_weight_anchor,
            loss_weights=self._valid_loss_weights(loss_weights),
            λ_weights=self._valid_λ_weights(λ_weights),
            AO_weight=self._valid_AO_weight(AO_weight),
            completed_at=datetime.now().isoformat(timespec='seconds'),
            raw_path=str(self.raw_path),
            cube_path=str(self.cube_path),
            cache_path=str(self.cache_path),
        )

        release = getattr(torch.cuda, 'empty_cache', None)
        gc.collect()
        if release is not None:
            release()

        return {'history': history, 'best_loss': best_loss, 'path': saved_path}


    def loss(self, field: torch.Tensor, fit_weights: FitWeights) -> torch.Tensor:
        """
        The loss of the fit for a simulated sparse field (simulate_sparse): its mismatch with the data (the sparse cube, minus
        background_floor when it is set), and the penalties on the parameters of the PSF model, read in its inputs manager (the
        simulation of the field leaves them there).
        """
        return self._loss_PSF(self._fit_cube(), field, fit_weights) + self._loss_LO(fit_weights) + self._loss_wing()


    def _loss_wing(self):
        ''' Keeps the wing flux fraction in [0, 1] (a physical fraction), with the weights of STD_fitter.py '''
        if not getattr(self.PSF_model, 'wing_kernel', False):
            return torch.zeros((), device=self.cube_sparse.device, dtype=self.cube_sparse.dtype)

        wing_f = self.PSF_model.inputs_manager['wing_frac_ctrl']
        return (self.force_positive_coef(wing_f) + self.force_positive_coef(1.0 - wing_f) * 1e2) * 0.025


    def _select_optimizable_variables(self, fit_params):
        """ Helper function to select which parameters of the PSF model should be optimized based on the user's choice """
        if isinstance(fit_params, str):
            fit_params = [fit_params]
        
        # Determine which parameters must be fitted
        PSF_params        = ['r0', 'dn', 'LO_coefs', 'F_ctrl', 'J_ctrl', 'L0', 'wind_speed_single', 'wind_dir_single', 'Cn2_weights',
                             'J_aniso', 'J_angle', 'wing_frac_ctrl', 'chrom_defocus_ctrl', # anisotropic jitter / wing / chromatic defocus regimes
                             'alpha_x_ctrl', 'alpha_y_ctrl', 'beta_ctrl', 'theta', # pixel-space Moffat parameters
                             'amp', 'b', 'alpha', 'beta', 'ratio']  # Moffat PSD params (PSFAO / hybrid modes)
        astrometry_params = ['dx_ctrl', 'dy_ctrl']
        photometry_params = ['bg_ctrl', 'F_norm_λ_ctrl', 'F_norm']

        if 'PSF' in fit_params and 'astrometry' in fit_params and 'photometry' in fit_params:
            fitable_set = None # all currently selected model parameters are optimized
        else:
            fitable_set = (PSF_params        if 'PSF'        in fit_params else []) + \
                          (astrometry_params if 'astrometry' in fit_params else []) + \
                          (photometry_params if 'photometry' in fit_params else [])

            optimizable_names = set(self.PSF_model.get_optimizable_param_names())
            fitable_set = [param for param in fitable_set if param in optimizable_names]
        return fitable_set


    # TODO: provide sources selection from outside
    def FitPSFModel(self, fit=['PSF', 'astrometry', 'photometry'], repeat=2, max_iter=200, loss_weights=None, λ_weights=None, AO_weight=1.0,
                    verbose=False, N_src_per_batch=None) -> None:
        """
        Fits the PSF model to the sources with a weight > 0 in sources_table, starting from the current parameters (the calibrator
        prediction, or an earlier fit). fit: any of 'PSF' (shape), 'astrometry' (sub-pixel shifts), 'photometry' (per-source fluxes).
        The simulated fields and the disentangled spectra are cleared: run SimulateField() again afterwards.
        The model is fitted to the sparse cube minus the automatic background_floor unless it has been disabled.

        loss_weights: {term: weight} replacing the default weights of these terms of the loss (the others keep theirs):
          'MSE'        900     squared residuals: the core and the inner halo;
          'MAE'        2.6     absolute residuals;
          'log'        500     squared log-ratio: every pixel by its relative error, the outer halo;
          'positive'   2.0     penalty on the model above the data, against over-subtraction where sources overlap; where the noise
                               dominates it holds the model under the data;
          'unit_flux'  0.2     keeps F close to 1;
          'LO'         1e-7    L2 of the LO aberrations (1e3 with suppress_LO_flag);
          'phase_bump' 1.5e-4  positivity of the phase bump (1e3 with suppress_bump_flag).
        For a model halo under the data a few px from the core, {'positive': 1.0, 'MSE': 1800} (the MSE term lifts the inner halo, the
        lower penalty keeps the outer one up; a lower 'positive' alone does not). On J0259 (faint_NGS_jitter=False) it lifts the 5-8 px
        ring of A from 7-8 % to 2-6 % under the data, varying from run to run, the peaks within ~1 %. For the dip in the AO-corrected
        region, AO_weight and λ_weights below do better and reproducibly.
        For a crowded field, {'positive': 0.2, 'log': 5e5}: where the sources overlap the default penalty holds the halos under the data
        and the log term weighs nothing (0.02 % of the loss). On ω Cen (.303, 490 sources) model / data around the 40 brightest sources
        goes from 0.91-0.94 to 0.96-1.02 at 4-32 px, with a lower MSE (16.9 against 17.4), and the flux of the faintest fifth of the
        sources relative to HST from 1.60 to 1.41 at 606 nm. The lower penalty does it ('log' alone changes nothing, 'positive': 0
        alone gives 1.49); 'log': 5e6 lifts the 8-16 px halo 5-10 % over the data.

        λ_weights: the weight of each sparse wavelength (ob.λ_sparse) in the loss: a list, or {nm: weight} for the nearest ones (the others
        keep 1), e.g. {928: 0}. The reddest sparse bin (921-935 nm) carries a wide halo the model does not have (an instrumental red halo,
        0.9-1.1 flux units above the sky still at 45-60 px from the sources, absent at 860 nm): it pulls the whole fit.
        AO_weight: the weight of the AO-corrected region of the fitted sources (0.25 r_c < r < r_c, r_c = λ / (2 DM pitch), 9 px at 485 nm
        to 17 px at 928 nm) relative to the rest of the field; 1 = uniform. The model halo dips there under the data otherwise.
        For the dip in the AO-corrected region: AO_weight=4, λ_weights={928: 0}. Over 485-860 nm, model / data in 0.5-1 r_c goes from
        0.85-0.89 to 0.93 for J0259 A (3 runs each), 0.94 to 0.99 for J0144, 0.88-0.95 to 0.95-1.01 for the J0957 images; the shoulder at
        1-1.5 r_c from 1.22 to 1.09 (J0259 A) and 1.15 to 1.01 (J0144); the cores within 2 %. AO_weight alone fills the dip but leaves the
        shoulder; leaving out 928 nm alone flattens the shoulder but not the dip.
        Recorded in fit_history and in the exported headers (FITLOSS).

        verbose: prints the loss at every iteration of every repeat. By default the fit prints one summary line at the end (the loss
        before and after, the iterations, the time), and a note when the last repeat stopped before converging.

        N_src_per_batch: the fitted sources simulated at a time. None (default): all of them when they fit in memory (memory_limit, or
        what is free on the device), otherwise as many as fit. In batches the loss and its gradient are the same as in one shot (the
        gradient is accumulated over the batches in two passes, see tools/batched_rendering.py), at 1.3x the time per iteration for
        batches of a few tens of sources (more for smaller ones) and a memory set by the batch instead of the number of sources:
        18-23 MB per source and wavelength for 111 px PSFs.
        """
        fit = [fit] if isinstance(fit, str) else list(fit)
        unknown = set(fit) - {'PSF', 'astrometry', 'photometry'}
        if unknown:
            raise ValueError(f"Unknown fit component(s) {sorted(unknown)}: use 'PSF', 'astrometry' and/or 'photometry'.")
        loss_weights = self._valid_loss_weights(loss_weights)
        AO_weight = self._valid_AO_weight(AO_weight)
        self._ensure_model()
        λ_weights = self._valid_λ_weights(λ_weights)
        if not (self.sources.table['weight'] > 1e-6).any():
            raise ValueError("No source is used for the fit (all weights are 0): set a weight > 0 in sources_table, e.g. for a point source.")

        # Vector to store the encoded PSF model parameters
        x_params = None

        optimizables_ = self._select_optimizable_variables(fit)
        weights_      = self._compute_fitting_weights(loss_weights, λ_weights, AO_weight)
        
        # The field of the fitted sources, in one shot when they fit in memory at once, otherwise in batches of sources
        batched    = BatchedField(self, weights_.subset, N_src_per_batch=N_src_per_batch, verbose=verbose)
        loss_start = [] # the loss at the starting parameters: the first evaluation of the optimizer

        def loss_fn(x): # composite loss function to minimize
            loss = batched.loss(x, lambda field: self.loss(field, weights_))
            if not loss_start:
                loss_start.append(loss.item())
            return loss

        t_start, iterations = time.time(), 0
        for _ in range(repeat):
            self._update_flux_norm()
            x_params, _, result = OptimizePSFModel(
                self.PSF_model,
                loss_fn,
                x_initial  = x_params.clone() if x_params is not None else None,
                max_iter   = max_iter,
                n_attempts = 1,
                verbose    = verbose,
                force_bfgs = True,
                include_params = optimizables_,
                report        = False, # the status of the last repeat is reported below
                return_result = True,
            )
            iterations += int(result['nit'])
        # NOTE: Intrinsic values inside PSF_model.inputs manager are updated automatically on every function call

        N_fitted, N_batch = len(weights_.subset), batched.sources_per_batch(True)
        in_batches = f" in batches of {N_batch}" if N_batch < N_fitted else ''
        print(f"Fitted {', '.join(fit)} on {N_fitted} source{'s' if N_fitted > 1 else ''}{in_batches}: loss {loss_start[0]:.4g} → "
              f"{float(result['fun']):.4g}, {iterations} iterations, {time.time() - t_start:.1f} s.")
        status = int(result.get('status', 0))
        if status == 1:
            print(f"Note: the last repeat stopped at max_iter={max_iter} before reaching the tolerance: more iterations or another repeat "
                  f"may still improve the fit.")
        elif status not in (0, 2):
            print(f"Warning: the fit stopped early: {result.get('message', 'unknown reason')}.")

        # The unit-flux normalization of the disentangling follows the fitted PSF shape (F_norm_λ is left as fitted with)
        self.stamp_fraction_ctrl = self._flux_normalization_terms()['stamp_fraction']
        self.fit_history.append({'fit': fit, 'repeat': repeat, 'max_iter': max_iter, 'loss_weights': loss_weights,
                                 'λ_weights': λ_weights, 'AO_weight': AO_weight, 'time': datetime.now().isoformat(timespec='seconds')})
        # The simulated fields and disentangled spectra belong to the parameters before the fit
        self._reset_simulation_products()

        # Clean up GPU memory after fitting
        gc.collect()
        torch.cuda.empty_cache()

    

    def _background_arguments(self, method: str) -> dict:
        """ The arguments of disentangle_flux that solve the background of the sparse wavelengths with a method of SimulateField """
        if method == 'median':
            return {'bg_mask': self._background_pixels()}
        if method == 'map':
            H, W = self.cube_sparse.shape[-2:]
            return {'bg_map': {'basis': self._map_axes(self._map_shape(), H, W), 'pixels': self._map_pixels(),
                               'smoothness': self.background_map['smoothness']}}
        return {}


    def _background_key(self, method):
        """ What identifies how a background was solved: the method with its settings; 'fixed' for given values """
        if not isinstance(method, str):
            return 'fixed'
        settings = {'median': self.background_mask, 'map': self.background_map}.get(method, {})
        return (method, *sorted(settings.items()))


    def _disentangle_sparse(self, bg_fixed=None, bg_arguments=None, N_src_per_batch=None) -> dict:
        """
        Disentangles the sparse field with the current PSF model and stores nothing: 'sources' [N_wvl, H, W] (the field without
        background), 'spectra_true' / 'spectra' [N_src, N_wvl] (total fluxes / the spectra that render the sources), 'level'
        [N_wvl] and 'structure' (nodes of a background map, None for a constant) of the background.
        """
        with torch.no_grad(): # in batches of sources within the memory limit
            _, PSFs, flux_normalization = BatchedField(self, N_src_per_batch=N_src_per_batch).render(return_PSFs=True)

        # The PSFs are disentangled normalized to unit flux over an infinite radius, so the fluxes are the total fluxes of the sources
        unit_flux = self._unit_flux_factor(full=False) # [N_wvl]
        I_sim, fluxes, level, *structure = self.disentangle_flux(
            self.sources.select(None),
            PSFs * unit_flux.view(1, -1, 1, 1),
            self.cube_sparse,
            solver='nonlinear',
            fixed_bg=bg_fixed,
            flux_reg=1e-7,
            pixel_weights=self.valid_mask.squeeze().to(self.cube_sparse.dtype), # the frame outside the valid field holds zeros, not data
            memory_limit=self.memory_limit,
            **(bg_arguments or {}),
        )
        structure  = structure[0] if structure else None
        background = level.view(-1, 1, 1) if structure is None else level.view(-1, 1, 1) + self._render_map(structure)
        return {'sources': I_sim - background, 'spectra_true': fluxes.T, 'spectra': fluxes.T * unit_flux / flux_normalization,
                'level': level, 'structure': structure}


    def _sparse_reference(self, method: str) -> tuple:
        """
        What the sparse wavelengths give to the background of the full spectrum solved with `method` ('median' or 'map'), on CPU:
        the residual of the sparse field, data − sources − background, [N_wvl, H, W] (zero outside the valid field), and the nodes
        of the structure of the map (None for 'median'). From the sparse field as SimulateField() left it when it was solved the
        same way; otherwise it is disentangled here, and what is stored for the sparse wavelengths is left as it is.
        """
        if self._disentangled['sparse'] and (self._background_solved or {}).get('sparse') == self._background_key(method):
            sources, structure = self.simulated_sparse.to(self.cube_sparse.device), self._map_nodes('sparse')
            background = self.GetBackground('sparse')
        else:
            if self.verbose:
                print(f"The background of the full spectrum starts from the sparse wavelengths: disentangling them ('{method}').")
            solved = self._disentangle_sparse(None, self._background_arguments(method))
            sources, structure = solved['sources'], solved['structure']
            background = solved['level'].view(-1, 1, 1) + (0.0 if structure is None else self._render_map(structure))
        residual = (self.cube_sparse - sources - background) * (self.valid_mask.squeeze() > 0)
        return torch.nan_to_num(residual).detach().cpu(), None if structure is None else structure.detach().cpu()


    def SimulateField(self, full_spectrum=False, disentangle_spectra=True, N_src_per_batch=None, N_λ_per_batch=None, force_cpu=True, λ_stride=None,
                      background=None) -> torch.Tensor:
        '''
        Simulates all the sources of the field, over the sparse wavelengths or the full spectrum (full_spectrum=True). With
        disentangle_spectra, the source spectra and a constant background per wavelength are solved from the data with the simulated
        PSFs (see GetSpectra). Returns the field without the background, which is kept in background_sparse / background_full
        (GetBackground() returns it ready to subtract from the cube).

        background: how the background is solved (None = self.background_method, 'median' by default):
          'median'  the constant for which the median of the residual (data − sources − background) between the sources vanishes, the
                    fluxes being the least-squares ones for it: the level of the field once the model of the sources is removed. The
                    pixels between the sources are those farther than 2 px from the faintest to 22 px from the brightest source of
                    the catalog and 30 px from the frame border (self.background_mask).
          'lsq'     solved with the fluxes in the same least-squares fit (the only method before 2026-12-11): the mean of what the
                    model leaves, pulled up by the light the model does not have (halos of bright stars beyond their PSF stamp,
                    uncatalogued sources).
          values    [N_λ] of the regime (or one number): the background is fixed to them and only the fluxes are solved. For the
                    sparse wavelengths, self.bg_prior does the same when background is None.
          'map'     a smooth map instead of a constant, for a crowded field: the light the model of the sources does not have (the
                    halos of bright stars beyond 30 px and beyond their PSF stamp, uncatalogued stars) is not flat, and the faint
                    sources pick up its local excess. The map is the bilinear interpolation of nodes every 30 px, which minimize
                    the absolute residual between the sources ('median' is the same with one node), see self.background_map and
                    disentangle_flux. For the full spectrum it is the map of the sparse wavelengths interpolated in wavelength,
                    plus a constant per slice solved as with 'median'. background_sparse / background_full hold the level of the
                    map, GetBackground() gives the map itself.
        For the full spectrum, 'median' and 'map' start from the sparse wavelengths (disentangled here the same way if SimulateField()
        has not done it; what is stored for them is not touched): the residual of the sparse field, interpolated in wavelength, is
        taken out of the residual of every slice before the median that gives its constant. A single slice is too noisy for that
        median: the light the model leaves between the sources is skewed, and with noise its median moves towards its mean. Solved
        slice by slice, the level came out 0.15-0.55 counts above the one of the binned slices (ω Cen, .303) and the faintest
        fifth of the stars lost 3-17 % of their flux in the full spectrum relative to the sparse one.
        The two agree in a field with a few sources (J0259: within 0.02 counts, except at 928 nm, where the wide red halo the model
        does not have counts as background for 'median': 0.5 counts, 2 % and 9 % of the fluxes of A and B). In a crowded field the
        fluxes of the faint sources depend on a fraction of a count: on ω Cen (~500 sources per cube) 0.4 counts change the fluxes of
        the faintest fifth of the stars by 30-60 %. There 'median' gives them 0.97-1.44 of their HST fluxes relative to the brightest
        fifth (cubes .303 and 7388e773, at 592, 631 and 806 nm), while 'lsq', 1-3 counts higher, leaves the faintest 20-50 % of the
        stars without flux.

        λ_stride: for the full spectrum, one slice in λ_stride simulated and the others interpolated (see the λ_stride property;
        None = self.λ_stride). The disentangling still solves every slice of the cube.

        The sources are simulated in batches that fit in memory_limit (None: what is free on the device), with the same result;
        N_src_per_batch sets the sources per batch instead (for the full spectrum: without disentangling only), N_λ_per_batch the
        wavelength slices per batch of the full spectrum (None = self.λ_batch_size; fewer when the PSFs of all the sources at that
        many slices do not fit). The disentangling stays within the memory limit too (see disentangle_flux).
        '''
        self._ensure_model()

        # The background of the disentangling: fixed values, or the method that solves it
        bg_fixed, bg_arguments, bg_structure, bg_reference, method = None, {}, None, None, None
        if disentangle_spectra:
            if background is None and not full_spectrum and self.bg_prior is not None:
                background = self.bg_prior
            method = self.background_method if background is None else background
            if isinstance(method, str):
                if method not in ('median', 'lsq', 'map'):
                    raise ValueError(f"background must be 'median', 'lsq', 'map' or the values of the background, got {method!r}.")
                if not full_spectrum:
                    bg_arguments = self._background_arguments(method)
                elif method != 'lsq':
                    # The sparse (binned) wavelengths give the full spectrum what single slices are too noisy for: the pattern of
                    # the light the model leaves between the sources (see bg_reference in disentangle_flux) and, for 'map', the
                    # map. Only a constant per slice is solved, on the same pixels
                    bg_reference, bg_structure = self._sparse_reference(method)
                    bg_arguments = {'bg_mask': self._map_pixels() if method == 'map' else self._background_pixels()}
            else:
                N_λ = self.N_wvl_full if full_spectrum else self.N_wvl
                bg_fixed = torch.as_tensor(method, dtype=torch.float32).flatten()
                if bg_fixed.numel() not in (1, N_λ):
                    raise ValueError(f"background must have one value or one per wavelength ({N_λ}), got {bg_fixed.numel()}.")
                bg_fixed = bg_fixed.expand(N_λ).clone()

        # ------------- In this branch, all spectral slices from the full range are simulated
        if full_spectrum:
            if N_λ_per_batch is None:
                N_λ_per_batch = self.λ_batch_size
            λ_stride = self._resolve_λ_stride(λ_stride)

            if disentangle_spectra:
                # Exposure-quality failures retain the existing soft weight of
                # 0.5, while the bad voxels found when the cube was loaded and the
                # confidently detected hot pixels are fully excluded.
                if getattr(self, 'mask_full', None) is None:
                    self._compute_mask_full()
                pixel_weights_full = self.mask_full.clip(0.5) * self.valid_mask.cpu()
                self._zero_bad_voxels(pixel_weights_full)

                # The PSFs are disentangled normalized to unit flux over an infinite radius, so the fluxes are the total fluxes of the sources
                unit_flux = self._unit_flux_factor(full=True).cpu() # [N_wvl_full]

                # This function simulates raw PSFs per λ-batch and disentangles in one go, so no need to simulate field here
                I_sim_full, fluxes_full, bg_full = self.disentangle_flux_batched(
                    λ_batch_size = N_λ_per_batch,
                    solver = 'linear', # for saving resources, let it be linear
                    verbose = False,
                    pixel_weights = pixel_weights_full,
                    PSF_scale = unit_flux,
                    λ_stride = λ_stride,
                    fixed_bg = bg_fixed,
                    bg_structure = bg_structure,
                    bg_reference = bg_reference,
                    **bg_arguments,
                )
                simulated = I_sim_full - bg_full.view(-1, 1, 1)
                self.background_full   = bg_full
                self._background_nodes = {**(self._background_nodes or {}), 'full': bg_structure}
                
                # Compute PSF normalization factors for the full spectral range. Without disentangling, it is done inside simulate_full()
                PSF_norm_factor_full = self.PSF_model.evaluate_splines(self.PSF_model.inputs_manager['F_norm_λ_ctrl'], self.PSF_model.λ_full_normed)
                F_norm = self.PSF_model.inputs_manager['F_norm']
                flux_normalization = (F_norm.view(-1, 1) * PSF_norm_factor_full).cpu()

                # Both are [N_src, N_wvl_full], on CPU
                self.sources.spectra_full_true = fluxes_full.T # True astrophysical disentangled spectrum (total flux)
                # Spectrum which is used for rendering PSFs in the field (raw PSF x flux_normalization x spectrum), used only for technical purposes
                self.sources.spectra_full = fluxes_full.T * unit_flux / flux_normalization
                self._λ_stride_spectra = λ_stride
                
            else:
                with torch.no_grad():
                    if N_src_per_batch is None:
                        simulated, _, _ = self.simulate_full(λ_batch_size=N_λ_per_batch, λ_stride=λ_stride)
                    else:
                        # The PSFs of N_src_per_batch sources over the whole spectrum are held at a time
                        simulated = None
                        for i in tqdm(range(0, len(self.sources), N_src_per_batch)):
                            src_subset = self.sources.select(list(range(i, min(i + N_src_per_batch, len(self.sources)))))
                            field = self.simulate_full(src_subset, λ_batch_size=N_λ_per_batch, force_cpu=force_cpu, λ_stride=λ_stride)[0]
                            simulated = field if simulated is None else simulated.add_(field)

            self.simulated_full = simulated.cpu() if force_cpu else simulated
            # TODO: what's up with the background subtraction here?
            # self.residue_full   = (self.cube_full - self.simulated_full.cpu().numpy()) * self.valid_mask.cpu().numpy() 
            
        # ------------- In this branch, only the fast simulation of the sparse subset is done
        else: #TODO: PSFs must add-up exactly to 1 per λ when getting the true spectrum
            if disentangle_spectra:
                solved = self._disentangle_sparse(bg_fixed, bg_arguments, N_src_per_batch)
                simulated = solved['sources']
                # The level of the background, and the nodes of its structure when it is a map (see GetBackground)
                self.background_sparse = solved['level']
                self._background_nodes = {**(self._background_nodes or {}), 'sparse': solved['structure']}
                # spectra_sparse is the spectrum which renders the sources (raw PSF x flux_normalization x spectrum), the true one is the total flux
                self.sources.spectra_sparse      = solved['spectra'] # update the previous spectra estimates with the disentangling results
                self.sources.spectra_sparse_true = solved['spectra_true']
            else:
                with torch.no_grad(): # in batches of sources within the memory limit
                    simulated = BatchedField(self, N_src_per_batch=N_src_per_batch).render()[0]

            self.simulated_sparse = simulated
            # self.residue_sparse = (self.cube_sparse - I_sim) * self.valid_mask

        if disentangle_spectra:
            regime = 'full' if full_spectrum else 'sparse'
            self._disentangled[regime] = True
            self._background_solved = {**(self._background_solved or {}), regime: self._background_key(method)}
            self._refresh_background()

        gc.collect()
        torch.cuda.empty_cache()

        return simulated if not force_cpu else simulated.cpu()


    @torch.no_grad()
    def SimulatePSFAtPosition(
        self,
        x_pix,
        y_pix,
        *,
        full_spectrum     = False,
        apply_crop_factor = True,
        λ_batch_size      = None,
        force_cpu         = True,
        verbose           = False,
        λ_stride          = None,
    ):
        """
        Simulate a single PSF at an arbitrary field position (in the science-cube
        pixel frame) and paste it into a zero canvas of the same spatial shape as
        the science cube. The PSF is independent of the sources stored in this
        observation - only the current PSF model parameters and the requested
        position are used.

        The chromatic crop factor (F_norm_λ) is applied so the PSF has the correct
        physical amplitude vs. λ, but the per-source F_norm scaling and any source
        spectrum are NOT applied - the returned PSF represents unit total flux per
        wavelength slice.

        Parameters
        ----------
        x_pix, y_pix : float
            Position in the full-field pixel frame (same convention as
            self.sources.table['x_peak'] / ['y_peak']). Sub-pixel values are
            allowed; ROI placement is quantised to the nearest integer pixel
            while the PSF is generated with sub-pixel angular offset via
            src_dirs_x / src_dirs_y.
        full_spectrum : bool
            If True, simulate over the full MUSE-NFM spectrum (N_wvl_full slices).
            Otherwise simulate over the current sparse wavelength grid.
        apply_crop_factor : bool
            Multiply the PSF by the chromatic crop factor (F_norm_λ).
        λ_batch_size, force_cpu, verbose :
            Forwarded to the underlying PSF-model machinery.
        λ_stride : int or None
            With full_spectrum=True, one slice in λ_stride simulated and the others interpolated
            (see the λ_stride property). Defaults to self.λ_stride.

        Returns
        -------
        field : torch.Tensor  [N_λ, H, W]
            Zero canvas with the simulated PSF pasted at (x_pix, y_pix).
        PSF   : torch.Tensor  [N_λ, N_pix, N_pix]
            The raw PSF stamp (crop factor optionally applied, no spectrum).
        ROI   : dict
            {
                "global": (slice_y, slice_x),  # location in the full field
                "local":  (slice_y, slice_x),  # visible portion of the PSF stamp
            }
        """
        self._ensure_model()
        if not hasattr(self.PSF_model, 'RenderPSFAtDirection'):
            raise NotImplementedError(
                f"SimulatePSFAtPosition requires a PSF model exposing RenderPSFAtDirection "
                f"(currently only PSFModelNFM). Got {type(self.PSF_model).__name__}."
            )

        # ── 1. Convert pixel position → angular direction (radians) ──────────
        pixel_scale = self.model_config['sensor_science']['PixelScale']  # [mas/pix]
        dx_pix = float(x_pix) - float(self.field_center[0, 0]) # column offset
        dy_pix = float(y_pix) - float(self.field_center[0, 1]) # row offset
        # TipTorch's x axis is the image row axis (src_dirs_x = tan(zenith) cos(azimuth), the azimuth counted from the rows, see
        # AddSourcesToModelConfig): the row offset goes to dir_x, the column offset to dir_y
        dir_x  = dy_pix * pixel_scale / rad2mas  # [rad]
        dir_y  = dx_pix * pixel_scale / rad2mas

        # ── 2. Simulate the raw PSF via the NFM wrapper ──────────────────────
        # It is rendered in the slot of source 0: its fitted astrometric shift is zeroed meanwhile, the PSF is centred on the stamp
        shift_names = [name for name in ('dx_ctrl', 'dy_ctrl', 'dx', 'dy') if name in self.PSF_model.get_param_names()]
        shift_backup = {name: self.PSF_model.inputs_manager[name][0:1].clone() for name in shift_names}
        try:
            for name in shift_names:
                self.PSF_model.inputs_manager[name][0:1] = 0.0
            PSF = self.PSF_model.RenderPSFAtDirection(
                dir_x         = dir_x,
                dir_y         = dir_y,
                full_spectrum = full_spectrum,
                λ_batch_size  = λ_batch_size if λ_batch_size is not None else self.λ_batch_size,
                force_cpu     = force_cpu,
                verbose       = verbose,
                λ_stride      = self._resolve_λ_stride(λ_stride),
            )
        finally:
            for name, value in shift_backup.items():
                self.PSF_model.inputs_manager[name][0:1] = value

        # ── 3. Apply the chromatic crop factor (F_norm_λ) if requested ───────
        # Mirrors the flux-normalisation logic used in simulate_sparse / simulate_full,
        # but without the per-source F_norm scaling or any source spectrum.
        if apply_crop_factor and 'F_norm_λ_ctrl' in self.PSF_model.get_param_names():
            λ_normed = self.PSF_model.λ_full_normed if full_spectrum else self.PSF_model.λ_sim_normed
            crop = self.PSF_model.evaluate_splines(self.PSF_model.inputs_manager['F_norm_λ_ctrl'], λ_normed).to(PSF.device)
            PSF = PSF * crop.reshape(-1, 1, 1)

        # ── 4. Compute ROI slices for pasting the PSF into the full field ────
        canvas_ref = self.cube_full if full_spectrum else self.cube_sparse
        H, W = canvas_ref.shape[-2], canvas_ref.shape[-1]

        N_pix = self.PSF_size
        half  = N_pix // 2
        extra = N_pix % 2
        xi, yi = int(round(float(x_pix))), int(round(float(y_pix)))
        x_min, x_max = xi - half, xi + half + extra
        y_min, y_max = yi - half, yi + half + extra

        x_min_img, x_max_img = max(x_min, 0), min(x_max, W)
        y_min_img, y_max_img = max(y_min, 0), min(y_max, H)
        x_min_roi = max(0, -x_min)
        y_min_roi = max(0, -y_min)
        x_max_roi = x_min_roi + (x_max_img - x_min_img)
        y_max_roi = y_min_roi + (y_max_img - y_min_img)

        global_slice = (slice(y_min_img, y_max_img), slice(x_min_img, x_max_img))
        local_slice  = (slice(y_min_roi, y_max_roi), slice(x_min_roi, x_max_roi))

        # ── 5. Paste into a fresh canvas matching the science cube shape ─────
        N_λ = PSF.shape[0]
        canvas = torch.zeros((N_λ, H, W), dtype=PSF.dtype, device=PSF.device)
        if (x_max_img > x_min_img) and (y_max_img > y_min_img):
            canvas[:, global_slice[0], global_slice[1]] = PSF[:, local_slice[0], local_slice[1]]

        return canvas, PSF, {"global": global_slice, "local": local_slice}


    # ------------------------------------------------------------------------------------------------------------------------------------
    # Products: spectra and PSFs of the sources
    # ------------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _is_full(spectral: str) -> bool:
        if spectral not in ('full', 'sparse'):
            raise ValueError(f"spectral must be 'full' or 'sparse', got '{spectral}'.")
        return spectral == 'full'


    def _spectra(self, positions: list[int], full: bool, warn: bool = True) -> tuple[torch.Tensor, np.ndarray, bool]:
        """
        Spectra of the extracted sources at 'positions' [N, N_λ] (CPU), their wavelengths [nm] and whether they are disentangled with the
        current PSF model and sources. Falls back to the initial PSF-core estimate when no disentangled spectrum exists.
        """
        regime = 'full' if full else 'sparse'
        true   = self.sources.spectra_full_true if full else self.sources.spectra_sparse_true
        λ      = np.asarray(self.λ_full if full else self.λ_sparse, dtype=float).ravel()

        if true is None:
            if warn:
                warnings.warn(f"The {regime} spectra are not disentangled yet: these are the approximate PSF-core estimates. "
                              f"Run SimulateField(full_spectrum={full}) to disentangle them.")
            spectra = self.sources.spectra_full if full else self.sources.spectra_sparse
            return spectra[positions].detach().cpu(), λ, False

        if warn and not self._disentangled[regime]:
            warnings.warn(f"The {regime} spectra were disentangled before the last change of the PSF model or of the sources: "
                          f"run SimulateField(full_spectrum={full}) again to update them.")
        return true[positions].detach().cpu(), λ, self._disentangled[regime]


    def GetSpectra(self, src=None, spectral: str = 'full'):
        """
        Spectra of the sources, by ID or name: a pandas Series for one source, a DataFrame with one column per source ID for several
        (None = all). The index is the wavelength in nm. attrs holds the flux 'unit', 'disentangled' and the 'names' of the sources.

        Once SimulateField has disentangled them, these are the total fluxes of the sources: the PSFs are normalized to unit flux over an
        infinite radius, the flux outside the PSF stamp estimated from the on-axis PSF (field variability neglected). Before that,
        'disentangled' is False and they are the averages over the PSF core of the data, a rough estimate of the shape only.

        spectral: 'full' (every slice of the cube) or 'sparse' (the binned wavelengths used for the fit).
        """
        full = self._is_full(spectral)
        self._ensure_sources()
        ids = self._resolve_ids(src)
        spectra, λ, disentangled = self._spectra(self._positions(ids), full)

        index = pd.Index(λ, name='wavelength [nm]')
        table = pd.DataFrame(spectra.numpy().T, index=index, columns=pd.Index(ids, name='ID'))
        table.attrs = {'unit': self.flux_unit, 'disentangled': disentangled, 'spectral': spectral,
                       'names': {ID: self._label(ID) for ID in ids}}
        if self._is_single(src):
            series = table[ids[0]]
            series.name  = self._label(ids[0])
            series.attrs = dict(table.attrs)
            return series
        return table


    def _stamp_header(self, origin: tuple, full: bool, ID=None, normalize=None, λ_stride=None) -> fits.Header:
        """ Header of a PSF stamp: the WCS of the cube shifted to the stamp (with the spectral axis for the full spectrum) and its metadata. """
        header = fits.Header()
        if self.cube_header is not None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', FITSFixedWarning)
                try:
                    wcs = WCS(self.cube_header)
                    wcs = wcs if full else wcs.celestial # the sparse wavelengths are not evenly spaced: they are given in SRCWAVE
                    header.update(wcs.to_header())
                    if 'CRPIX1' in header:
                        header['CRPIX1'] -= origin[0]
                        header['CRPIX2'] -= origin[1]
                except Exception:
                    pass
        header['STAMPX0'] = (int(origin[0]), 'x of stamp pixel [0,0] in the cube, 0-based')
        header['STAMPY0'] = (int(origin[1]), 'y of stamp pixel [0,0] in the cube, 0-based')
        header['LTV1']    = (-int(origin[0]), 'physical (cube) pixel = stamp pixel - LTV1')
        header['LTV2']    = (-int(origin[1]), 'physical (cube) pixel = stamp pixel - LTV2')
        header['PSFNORM'] = (str(normalize), 'sum|peak|total: unit per slice; flux: source')
        header['SPECTRAL'] = ('full' if full else 'sparse', 'wavelength sampling')
        if full and λ_stride is not None:
            header['LSTRIDE'] = (int(λ_stride), 'PSF slices simulated 1 in LSTRIDE, interpolated')
        if ID is not None:
            header['SRCID']   = (int(ID), 'source ID in sources_table')
            header['SRCNAME'] = (self._label(ID), 'source name, or ID')
        return header


    def GetPSFs(
        self,
        src            = None,
        *,
        at             = None,
        spectral: str  = 'full',
        normalize: str | None = 'sum',
        λ_batch_size   = None,
        verbose: bool  = False,
        λ_stride       = None,
    ):
        """
        PSFs of the sources (by ID or name) or at arbitrary field positions, from the current PSF model.

        Returns a PSFCube for one source / position, a dict {ID: PSFCube} for several sources (None = all) and a list for several positions.

        Parameters
        ----------
        src : ID, name, or a list of them
            Sources whose PSFs are rendered. Each PSF includes the source's fitted sub-pixel shift, so it is aligned with the data around it.
        at : (x, y) or [(x, y), ...]
            Field positions in pixels of the science cube instead of sources: the PSF there, centred on the stamp (e.g. for a target
            that has no source in the catalog).
        spectral : 'full' or 'sparse'
            Every slice of the cube (slower) or the binned wavelengths of the fit.
        normalize : 'sum', 'peak', 'total', 'flux' or None
            'sum': unit sum per slice over the stamp. 'peak': unit peak per slice. 'total': unit flux per slice over an infinite radius, so
            the stamp holds the fraction of the flux that falls inside it (the PSFs the spectra are disentangled with; on-axis estimate).
            'flux': the source as rendered in the model field, i.e. the 'total' PSF times its spectrum (needs a source; disentangle the
            spectra with SimulateField first for the final products). None: raw model output.
        λ_stride : int or None
            For the full spectrum, one slice in λ_stride simulated and the others interpolated (see the λ_stride property). None: the
            value of the observation, self.λ_stride. Recorded as LSTRIDE in the header.
        """
        if normalize not in ('sum', 'peak', 'total', 'flux', None):
            raise ValueError(f"normalize must be 'sum', 'peak', 'total', 'flux' or None, got '{normalize}'.")
        if src is not None and at is not None:
            raise ValueError("Give either src or at, not both.")
        full = self._is_full(spectral)
        self._ensure_model()

        λ = np.asarray(self.λ_full if full else self.λ_sparse, dtype=float).ravel()
        N = self.PSF_model.model.N_pix
        λ_batch_size = self.λ_batch_size if λ_batch_size is None else λ_batch_size
        λ_stride = self._resolve_λ_stride(λ_stride)

        # ---- PSFs at field positions
        if at is not None:
            if normalize == 'flux':
                raise ValueError("normalize='flux' needs a source spectrum: use src=, or 'sum' / 'peak' with at=.")
            points = np.atleast_2d(np.asarray(at, dtype=float))
            cubes = []
            for x, y in points:
                _, PSF, _ = self.SimulatePSFAtPosition(x, y, full_spectrum=full, apply_crop_factor=False, λ_batch_size=λ_batch_size,
                                                       verbose=verbose, λ_stride=λ_stride)
                origin = (int(round(x)) - N // 2, int(round(y)) - N // 2)
                cubes.append(PSFCube(
                    data        = self._normalize_PSFs(PSF.detach().cpu().float(), full, normalize).numpy(),
                    wavelengths = λ,
                    origin      = origin,
                    normalize   = normalize,
                    header      = self._stamp_header(origin, full, normalize=normalize, λ_stride=λ_stride),
                ))
            return cubes[0] if np.ndim(at) == 1 else cubes

        # ---- PSFs of sources
        ids = self._resolve_ids(src)
        positions = self._positions(ids)
        PSFs  = self._source_PSFs(positions, full, λ_batch_size, verbose, λ_stride)
        cubes = self._PSF_cubes(ids, positions, self._normalize_PSFs(PSFs, full, normalize, positions), full, normalize, λ_stride)
        return cubes[ids[0]] if self._is_single(src) else cubes


    def _source_PSFs(self, positions: list[int], full: bool, λ_batch_size: int, verbose: bool, λ_stride: int) -> torch.Tensor:
        """ The raw PSFs [N, N_λ, N_pix, N_pix] (CPU) of the extracted sources at 'positions', with their fitted sub-pixel shifts. """
        with torch.no_grad():
            if full:
                PSFs, _ = self._simulate_spectral_range(src_ids=positions, λ_batch_size=λ_batch_size, sequential=True, verbose=verbose,
                                                        force_cpu=True, λ_stride=λ_stride)
            else:
                PSFs = self.simulate_sparse(src_subset=self.sources.select(positions), return_PSFs=True)[1] # the sparse wavelengths of the fit
        return PSFs.cpu().float()


    def _normalize_PSFs(self, PSFs: torch.Tensor, full: bool, normalize: str | None, positions: list[int] | None = None) -> torch.Tensor:
        """ Raw PSFs [..., N_λ, N_pix, N_pix] normalized as GetPSFs(normalize=...); 'flux' needs the positions of their sources. """
        if normalize == 'flux':
            # The same scaling as simulate_sparse / simulate_full: the source's flux normalization times its rendering spectrum
            λ_normed = self.PSF_model.λ_full_normed if full else self.PSF_model.λ_sim_normed
            crop     = self.PSF_model.evaluate_splines(self.PSF_model.inputs_manager['F_norm_λ_ctrl'], λ_normed).cpu()
            F_norm   = self.PSF_model.inputs_manager['F_norm'][positions].view(-1, 1).cpu()
            spectra  = (self.sources.spectra_full if full else self.sources.spectra_sparse)[positions].detach().cpu()
            if not self._disentangled['full' if full else 'sparse']:
                warnings.warn("normalize='flux' scales the PSFs with spectra that are not disentangled with the current model: "
                              f"run SimulateField(full_spectrum={full}) first for the final products.")
            return PSFs * (F_norm * crop * spectra).detach().view(len(positions), -1, 1, 1)
        if normalize == 'total':
            return PSFs * self._unit_flux_factor(full).detach().cpu().view(-1, 1, 1)
        if normalize == 'sum':
            return PSFs / PSFs.sum(dim=(-2, -1), keepdim=True)
        if normalize == 'peak':
            return PSFs / PSFs.amax(dim=(-2, -1), keepdim=True)
        return PSFs


    def _PSF_cubes(self, ids: list, positions: list[int], PSFs: torch.Tensor, full: bool, normalize, λ_stride: int) -> dict:
        """ {ID: PSFCube} of normalized source PSFs [N, N_λ, N_pix, N_pix], each with its place in the cube (origin, WCS). """
        λ = np.asarray(self.λ_full if full else self.λ_sparse, dtype=float).ravel()
        cubes = {}
        for i, (ID, pos) in enumerate(zip(ids, positions)):
            (y0, _), (x0, _) = self.sources.slices_global[pos]
            (ly0, _), (lx0, _) = self.sources.slices_local[pos]
            origin = (int(x0 - lx0), int(y0 - ly0)) # the stamp may start outside the cube at the edges of the field
            cubes[ID] = PSFCube(
                data        = PSFs[i].numpy(),
                wavelengths = λ,
                origin      = origin,
                ID          = ID,
                name        = self.sources_table.at[ID, 'name'],
                normalize   = normalize,
                unit        = self.flux_unit if normalize == 'flux' else '',
                header      = self._stamp_header(origin, full, ID=ID, normalize=normalize, λ_stride=λ_stride),
            )
            if normalize == 'flux':
                cubes[ID].header['BUNIT'] = self.flux_unit
        return cubes


    @property
    def display(self) -> dict:
        """
        How the field plots are rendered (DisplayField, DisplaySimulation and its zooms): 'scale' ('log', 'linear' or 'equalize') and, per
        spectral regime ('sparse', 'full'), the colour settings (saturation, contrast, wb_shift, mg_shift; vmin: the floor of 'log' /
        'linear'; noise_sigma: 'equalize' spreads the pixels above the sky noise, median + noise_sigma robust sigmas, and leaves the noise
        black; None equalizes every pixel). Negative intensities are clipped after combining wavelengths for data and model.
        abs_per_slice controls the residual only. The intensity mapping is recomputed when the background changes and shared
        by every plot of that regime, so the field plot and the data, model and residual panels have the same colours and brightness
        ('log': from the floor vmin to 0.85 of the brightest pixel of the field). 'zoom_pad': the padding [px] of zoom_in, see
        _sources_ROI.
        Edit in place, e.g. ob.display['scale'] = 'equalize' or ob.display['sparse']['saturation'] = 1.5: the mapping follows.
        ResetDisplay() restores the defaults. Untouched settings follow DISPLAY_DEFAULTS when they change (autoreload). Saved by
        SaveState when edited.
        """
        current, base = getattr(self, '_display', None), getattr(self, '_display_base', None)
        # Created lazily; refreshed for an OB whose settings predate the record of their defaults, or whose settings are the untouched
        # copy of older defaults (both happen in a running kernel when the defaults change under autoreload). Edited settings are kept
        if current is None or base is None or (current == base and base != DISPLAY_DEFAULTS):
            self._display, self._display_base = deepcopy(DISPLAY_DEFAULTS), deepcopy(DISPLAY_DEFAULTS)
        return self._display


    def ResetDisplay(self) -> None:
        """ Restores the default rendering of the field plots (DISPLAY_DEFAULTS, see display), discarding the changes to ob.display. """
        self._display = self._display_base = None
        self.__dict__.pop('_display_mappings', None)


    def _display_background(self, regime: str, ROI=None) -> torch.Tensor:
        ''' Current estimate on CPU, cropped to ROI for a spatial map. '''
        background = self.GetBackground(regime).detach().float().cpu()
        return background if ROI is None or background.shape[-1] == 1 else background[ROI]


    def _display_kwargs(self, regime: str, cmap=None) -> dict:
        ''' The DisplaySpectralCube settings of the field plots of a regime (see display): colours, scale and the shared intensity mapping,
            computed once from the data minus background of the whole valid field '''
        config = self.display
        scale, settings = config['scale'], config[regime]
        if scale not in ('equalize', 'log', 'linear'):
            raise ValueError(f"display['scale'] must be 'equalize', 'log' or 'linear', got {scale!r}.")
        colours = {key: settings[key] for key in ('saturation', 'contrast', 'wb_shift', 'mg_shift')}
        abs_per_slice = settings.get('abs_per_slice', scale != 'equalize')
        λ = np.linspace(440, 750, self.N_wvl_full if regime == 'full' else self.N_wvl) # false colours

        key = (regime, scale, cmap, tuple(sorted(settings.items())))
        cache = self.__dict__.setdefault('_display_mappings', {})
        if key not in cache:
            cube = torch.as_tensor(self.cube_full if regime == 'full' else self.cube_sparse)[self.ROI_plot].float().cpu()
            reference = (cube - self._display_background(regime, self.ROI_plot)).numpy()
            del cube
            if cmap is None: # RGB rendering
                _, low, high = _cube_to_RGB_array(reference, λ, settings['vmin'], None, scale, **colours,
                                                  noise_sigma=settings.get('noise_sigma', 3.0), absolute=False)
            else:            # colormap of the mean over λ
                image = np.nan_to_num(np.maximum(reference.mean(axis=0), 0))
                positive = image[image > 0]
                low, high = (equalization_levels(image, settings.get('noise_sigma', 3.0)), None) if scale == 'equalize' else \
                            (settings['vmin'], float(np.percentile(positive, 97.5)) if len(positive) else 0.0)
                if high is not None and high <= low:
                    high = low + 1.0
            cache[key] = (low, high)
        low, high = cache[key]

        kwargs = dict(wavelengths=λ, cmap=cmap, scale=scale, abs_per_slice=abs_per_slice, **colours)
        if scale == 'equalize':
            kwargs['levels'] = low
        else:
            kwargs['vmin'], kwargs['vmax'] = low, high
        return kwargs


    def _sources_ROI(self) -> tuple:
        ''' The square region holding all the sources of the catalog (for zoom_in), with a margin of half a PSF stamp (PSF_size / 2,
            the extent of the simulated PSFs) plus display['zoom_pad'] pixels, inside the cube. The whole valid field without sources. '''
        table = self.sources_table
        if table is None or len(table) == 0:
            return self.ROI_plot
        H, W = self.cube_sparse.shape[-2:]
        x, y = table['x_peak'].to_numpy(dtype=float), table['y_peak'].to_numpy(dtype=float)
        half = max(np.ptp(x), np.ptp(y)) / 2 + self.PSF_size / 2 + self.display.get('zoom_pad', DISPLAY_DEFAULTS['zoom_pad'])
        x_c, y_c = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        x0, x1 = max(0, int(np.floor(x_c - half))), min(W, int(np.ceil(x_c + half)) + 1)
        y0, y1 = max(0, int(np.floor(y_c - half))), min(H, int(np.ceil(y_c + half)) + 1)
        return (Ellipsis, slice(y0, y1), slice(x0, x1))


    def DisplayField(self, cmap=None, zoom_in=False, show_markers=True, show_ids=None, full_spectrum=None):
        """ Display the field as in the data panel of DisplaySimulation (see display).
            By default use the sparse cube until full-spectrum disentangling completes, then the full cube.
            Set full_spectrum explicitly to select either cube. GetBackground supplies the current estimate.
            zoom_in crops to the sources at the brightness of the whole field.
            show_markers draws circles. Labels (name or ID) follow show_markers unless show_ids is set explicitly.
            Above 100 sources, circles are smaller and only the ten highest peak_value sources are labelled. """

        if self.sources_table is None:
            raise ValueError("There are no sources: run DetectSources() or AddSources() first.")

        src_table = self.sources_table.reset_index()
        if len(src_table) == 0:
            warnings.warn("The sources table is empty: the field is displayed without sources.")

        if full_spectrum is None:
            full_spectrum = self._disentangled['full']
        regime = 'full' if full_spectrum else 'sparse'
        cube = self.cube_full if full_spectrum else self.cube_sparse
        display_kwargs = self._display_kwargs(regime, cmap)
        background = self.GetBackground(regime).to(cube.device)

        DisplaySpectralCube(
            cube - background,
            absolute     = False,
            sources      = src_table,
            ROI          = self._sources_ROI() if zoom_in else self.ROI_plot,
            show_markers = show_markers,
            show_ids     = show_markers if show_ids is None else show_ids,
            figsize      = (8, 8),
            **display_kwargs,
        )


    @staticmethod
    def disentangle_flux(
        srcs: SourcesSubset,
        PSFs,
        data_cube,
        solver           = 'linear',  # 'linear' | 'nonlinear'
        rcond            = None,      # not used: kept for the calls that pass it (it only acted on the CPU)
        n_iter           = 1000,
        lr               = 1e-2,
        init_from_lstsq  = True,
        bg_unconstrained = True,
        verbose          = False,
        nan_policy       = "zero",
        grad_clip        = None,
        preferred_device = None,
        field_crop       = None,   # (slice_y, slice_x) to restrict pixel space during the solve; output is always full-field
        fixed_bg         = None,   # Optional fixed background [N_wvl] or [N_wvl, 1, 1]; if provided, bg is not solved
        flux_reg         = 0.0,    # L2 regularization weight on spectrum, relative to the sum of squared residuals (both solvers); prevents blowup from collinear/overlapping PSFs
        flux_prior       = None,   # [N_wvl, N_src] prior target for spectrum regularization; if None, regularizes towards zero
        pixel_weights    = None,   # Optional per-pixel weights for the data term, [H, W] or chromatic [N_wvl, H, W]; e.g. to mask out (0) or down-weight broken pixels
        memory_limit     = None,   # [GB] cap on the memory of the process on the device (see MUSEObservation.memory_limit); None: what is free
        bg_mask          = None,   # [H, W] bool, the pixels between the sources: the background is then the robust one (see below) instead of the least-squares one
        bg_passes        = 6,      # at most this many flux solves for the robust background (non-linear solver)
        bg_map           = None,   # {'basis': (gy [my, H], gx [mx, W]), 'pixels': [H, W] bool, 'smoothness': float}: the background is a map (see below)
        bg_reference     = None,   # [N_wvl, H, W] with bg_mask: what the model leaves between the sources apart from the constant (see below)
    ):
        """
        Does spectral disentangling of the sources in the field: per wavelength, solves the fluxes of the sources and a constant
        background from  Σ_k flux_k · PSF_k + bg ≈ I_data  in the least-squares sense. The PSFs are assumed to be known and fixed.
        Can do this with a single linear solve or with an iterative non-linear optimization enforcing non-negativity on the
        spectra and optionally on the background as well.

        The background is, per wavelength:
        - fixed_bg, when given: only the fluxes are solved;
        - with bg_mask, the robust one: the constant for which the median over the pixels of bg_mask (with a weight > 0) of the residual
          data − Σ_k flux_k · PSF_k − bg vanishes, the fluxes being the least-squares ones for that constant. It is the level of the
          field between the sources once their model is removed, and does not follow the pixels the model leaves bright (the halo
          of bright stars beyond their PSF stamp, uncatalogued sources). bg_reference, if given, is subtracted from that residual
          before its median: the image of what the model leaves there, known from data with less noise (for the slices of the
          full spectrum: the residual of the binned wavelengths). That light is skewed (a few bright patches), and noise added to
          a skewed distribution moves its median towards its mean: in a single noisy slice the constant comes out too high, by
          0.15-0.55 counts on an ω Cen cube. With the pattern removed, what is left is the constant plus noise, whose median is
          the constant whatever the noise;
        - otherwise the least-squares one, solved with the fluxes: the mean of what the model leaves, pulled up by those pixels. In a
          crowded field it comes out too high and the faintest sources lose their flux.
        - with bg_map, a map instead of a constant: Σ_ab nodes[a, b] · gy[a, y] · gx[b, x], the bilinear interpolation of a coarse grid
          of nodes (MUSEObservation._map_axes). The nodes minimize the sum of the absolute residuals over bg_map['pixels'] (the
          pixels between the sources, with a weight > 0), the fluxes being the least-squares ones for the map: the generalization
          of the robust constant, whose median is this minimum for one node. bg_map['smoothness'] weighs a penalty on the second
          differences of the nodes, relative to the data term: it holds the nodes that have few pixels. Returns four values then:
          bg is the level of the map (its median over the fitted pixels) and the fourth the nodes of its structure, map − level.

        Both solvers work on the normal equations of the fit (tools.batched_rendering.normal_equations), which are accumulated over
        bands of the field within the memory limit: the memory is the one of the PSF stamps, whatever the number of sources.
        A wavelength whose equations are singular (e.g. a source without valid pixels) gets the minimum-norm solution.

        pixel_weights, if provided, weights each pixel's contribution to the solve (weighted least-squares for the linear solver,
        weighted data loss for the nonlinear one), e.g. to mask out (weight 0) or down-weight broken/untrustworthy pixels. It can
        be shared across all wavelengths ([H, W]) or chromatic ([N_wvl, H, W], matching data_cube). field_crop zeroes the weights
        outside of it. Both only affect the fit, not the rendered I_sim.

        Returns
        -------
        I_sim    : torch.Tensor  [N_wvl, H, W]  the sources and the background
        spectrum : torch.Tensor  [N_wvl, N_src]
        bg       : torch.Tensor  [N_wvl]
        nodes    : torch.Tensor  [N_wvl, my, mx], with bg_map only
        """
        N_src, N_wvl = PSFs.shape[:2]
        device = preferred_device if preferred_device is not None else PSFs.device
        dtype  = PSFs.dtype
        solver = solver.lower().replace('_', '')

        def _sanitize(x, name):
            if torch.isfinite(x).all(): return x
            if nan_policy == "raise": raise FloatingPointError(f"{name} contain(s) {(~torch.isfinite(x)).sum().item()} NaN/Inf values.")
            if nan_policy == "zero" : return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            raise ValueError("nan_policy must be 'zero' or 'raise'.")

        def _tensor(x, name):
            return _sanitize((x if isinstance(x, torch.Tensor) else torch.tensor(x)).to(device=device, dtype=dtype), name)

        PSFs, data_cube = _tensor(PSFs, "PSFs"), _tensor(data_cube, "Data")
        H, W = data_cube.shape[-2:]

        # Weights of the pixels in the fit [N_wvl, H, W], None = 1: pixel_weights (a 2-D map [H, W] applies at every wavelength),
        # zero outside of field_crop
        weights = None
        if pixel_weights is not None:
            weights = _tensor(pixel_weights, "pixel_weights").clamp_min(0)
            if weights.ndim not in (2, 3):
                raise ValueError(f"pixel_weights must be 2-D [H, W] or 3-D [N_wvl, H, W], got shape {tuple(weights.shape)}")
            if weights.shape[-2:] != (H, W):
                raise ValueError(f"pixel_weights spatial shape {tuple(weights.shape[-2:])} must match data_cube's {(H, W)}")
        if field_crop is not None:
            inside = torch.zeros(H, W, device=device, dtype=dtype)
            inside[field_crop[-2], field_crop[-1]] = 1.0
            weights = inside if weights is None else weights * inside
        if weights is not None:
            weights = weights.expand(N_wvl, H, W)

        # Optional fixed per-wavelength background. When provided, skips bg solving
        if fixed_bg is not None:
            fixed_bg = _tensor(fixed_bg, "fixed_bg")
            if fixed_bg.numel() == 1:
                fixed_bg = fixed_bg.reshape(1).repeat(N_wvl)
            elif fixed_bg.shape[0] != N_wvl:
                raise ValueError(f"fixed_bg first dimension must be N_wvl={N_wvl}, got shape {tuple(fixed_bg.shape)}")
            fixed_bg = fixed_bg.reshape(N_wvl, -1).mean(dim=-1).double() # [N_wvl]

        # The χ² of the fit per wavelength as a quadratic form of the unknowns u = (spectrum, bg), uᵀ·M·u − 2·rhsᵀ·u + const, in float64
        with torch.no_grad():
            M_all, rhs_all, const_all = normal_equations(PSFs, srcs, data_cube, weights, memory_limit)
            loss_norm = M_all[:, -1, -1].sum().clamp_min(torch.finfo(dtype).eps) # total weight of the fitted pixels

        def _system(bg, image=None):
            """ The quadratic form of the fit: of (spectrum, bg), or of the spectrum alone for a fixed bg [N_wvl], subtracted from the data.
                image = (PSFᵀ·W·image [N_wvl, N_src], Σ W·(data − image)² [N_wvl]): a fixed background image instead of bg """
            with torch.no_grad():
                if bg is None:
                    M, rhs, const = M_all.clone(), rhs_all.clone(), const_all
                elif image is not None:
                    rhs, const = rhs_all[:, :-1] - image[0], image[1]
                    M = M_all[:, :-1, :-1].clone()
                else:
                    const = const_all - 2 * bg * rhs_all[:, -1] + bg.pow(2) * M_all[:, -1, -1]
                    rhs   = rhs_all[:, :-1] - bg.view(-1, 1) * M_all[:, :-1, -1]
                    M     = M_all[:, :-1, :-1].clone()

                # Tikhonov regularization of the spectrum towards the prior: + flux_reg · |spectrum − prior|². The background is not penalized
                if flux_reg > 0:
                    prior = torch.zeros_like(rhs[:, :N_src]) if flux_prior is None else flux_prior.to(rhs)
                    M[:, :N_src, :N_src] += flux_reg * torch.eye(N_src, device=device, dtype=M.dtype)
                    rhs[:, :N_src]       += flux_reg * prior
                    const = const + flux_reg * prior.pow(2).sum(dim=-1)
            return M, rhs, const

        def _least_squares(M, rhs):
            """ The minimum of the χ²: M·u = rhs """
            L, info = torch.linalg.cholesky_ex(M)
            u = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
            singular = info != 0
            if singular.any(): # minimum-norm solution
                u[singular] = torch.linalg.lstsq(M[singular].cpu(), rhs[singular].unsqueeze(-1).cpu(), driver='gelsd').solution.squeeze(-1).to(u)
            return _sanitize(u, "least-squares solution")

        def _field(spectrum):
            """ The sources with the spectrum [N_wvl, N_src], without background """
            I_src = torch.zeros_like(data_cube)
            add_ROIs(I_src, PSFs * spectrum.T.to(dtype).view(N_src, N_wvl, 1, 1), srcs.slices_local, srcs.slices_global)
            return I_src

        def softplus_inv(y):
            eps = torch.finfo(y.dtype).eps
            y   = y.clamp_min(eps)
            return torch.where(y > 20.0, y, torch.log(torch.expm1(y).clamp_min(eps)))

        def _solve(bg, image=None):
            """ spectrum [N_wvl, N_src] (non-negative) and bg [N_wvl] of the fit: bg solved with the fluxes (None) or fixed; or a fixed
                background image (see _system) """
            M, rhs, const = _system(bg, image)

            # ======================== Linear solver ========================
            with torch.no_grad():
                if solver == 'linear' or init_from_lstsq:
                    u = _least_squares(M, rhs)
                    spectrum_init, bg_init = u[:, :N_src].clamp(min=0), (u[:, N_src] if bg is None else bg)
                if solver == 'linear':
                    return spectrum_init, bg_init

            # ======================== Non-linear solver ========================
            # The spectra (and optionally the background) are kept positive by a softplus and the χ² is minimized with Adam. It is
            # evaluated from M and rhs, so an iteration costs N_src² operations per wavelength, whatever the size of the field.
            # Initialized from the least-squares solution (warm-starting across λ-batches is not useful here: spectra vary strongly
            # per wavelength while only PSF shape is smooth, so least squares give a better starting point every time)
            with torch.no_grad():
                if init_from_lstsq:
                    raw_spectrum_init = softplus_inv(spectrum_init)
                    raw_bg_init       = bg_init if bg_unconstrained else softplus_inv(bg_init.clamp_min(0))
                else:
                    raw_spectrum_init = torch.zeros_like(rhs[:, :N_src])
                    raw_bg_init       = torch.zeros_like(const)

            raw_spectrum = torch.nn.Parameter(raw_spectrum_init.clone())
            raw_bg       = torch.nn.Parameter(raw_bg_init.clone()) if bg is None else None
            optim_params = [raw_spectrum] + ([] if raw_bg is None else [raw_bg])
            optimizer    = torch.optim.Adam(optim_params, lr=lr)

            def _unknowns():
                spectrum = F.softplus(raw_spectrum)
                if raw_bg is None:
                    return spectrum
                return torch.cat([spectrum, (raw_bg if bg_unconstrained else F.softplus(raw_bg)).unsqueeze(-1)], dim=-1)

            # The loss is the mean weighted squared residual of the pixels plus the regularization, divided by the same number: the
            # objective of the least-squares solve. (A mean over the spectrum entries instead weighted the regularization ~N_pix / N_src
            # times more, and Adam drifted the fluxes low by about n_iter * lr flux units.)
            with torch.enable_grad():
                for i in range(n_iter):
                    optimizer.zero_grad(set_to_none=True)
                    u    = _unknowns()
                    loss = ((u * (torch.einsum('lij,lj->li', M, u) - 2 * rhs)).sum() + const.sum()) / loss_norm

                    if not torch.isfinite(loss):
                        if verbose: print(f"iter {i:05d} | non-finite loss, stopping")
                        break

                    loss.backward()

                    if grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(optim_params, grad_clip)

                    # Sanitize gradients in-place before the step
                    with torch.no_grad():
                        for p in optim_params:
                            if p.grad is not None and not torch.isfinite(p.grad).all():
                                p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)

                    optimizer.step()

                    if verbose and (i % 100 == 0 or i == n_iter - 1):
                        print(f"iter {i:05d} | loss = {loss.item():.6e}")

            with torch.no_grad():
                u = _sanitize(_unknowns(), "final spectrum")
                return u[:, :N_src], (u[:, N_src] if bg is None else bg)

        def _output(I_src, spectrum, bg):
            return _sanitize(I_src + bg.to(dtype).view(N_wvl, 1, 1), "Simulated field"), spectrum.to(dtype), bg.to(dtype)

        if fixed_bg is not None or (bg_mask is None and bg_map is None):
            spectrum, bg = _solve(fixed_bg)
            with torch.no_grad():
                return _output(_field(spectrum), spectrum, bg)

        # ======================== Background map ========================
        # As the robust constant below, with the nodes b [N_wvl, K] of the map in place of the constant: the fluxes are linear in
        # them, spectrum(b) = f0 − R·b, with R the fluxes that fit the image of every node, and so is the residual on the pixels
        # between the sources, r0 − Q·b, with Q = (node images) − sources(R). The nodes minimize Σ|r0 − Q·b| (iteratively reweighted
        # least squares) plus the curvature penalty. The non-linear solver then fits the fluxes for that map under their
        # constraint, and the nodes are corrected from the residual it leaves until the correction is negligible.
        if bg_map is not None:
            f64 = torch.float64
            with torch.no_grad():
                gy, gx = (axis.to(device=device, dtype=f64) for axis in bg_map['basis'])
                (my, mx), smoothness = (gy.shape[0], gx.shape[0]), float(bg_map.get('smoothness', 0.0))
                K = my * mx
                between = torch.as_tensor(bg_map['pixels'], device=device).bool().reshape(-1).nonzero().squeeze(-1)
                if between.numel() == 0:
                    raise ValueError("bg_map['pixels'] selects no pixel: the background map needs pixels between the sources.")
                fitted = None if weights is None else weights.reshape(N_wvl, -1)[:, between] > 0
                if N_wvl * between.numel() * K * PSFs.element_size() > 0.5 * available_memory(device, memory_limit):
                    raise MemoryError(f"The background map ({my} x {mx} nodes measured on {between.numel()} pixels at {N_wvl} wavelengths) does "
                                      f"not fit in the memory limit: use a larger spacing of the nodes.")

                # PSFᵀ·W·(node images) [N_wvl, N_src, K], from the stamps (the node images are separable in y and x)
                AWG = torch.zeros(N_wvl, N_src, K, device=device, dtype=f64)
                for k, (((v0, v1), (u0, u1)), ((y0, y1), (x0, x1))) in enumerate(zip(srcs.slices_local, srcs.slices_global)):
                    stamp = PSFs[k, :, v0:v1, u0:u1].to(f64)
                    if weights is not None:
                        stamp = stamp * weights[:, y0:y1, x0:x1]
                    AWG[:, k] = (gy[:, y0:y1] @ stamp @ gx[:, x0:x1].T).reshape(N_wvl, K)

                zero = torch.zeros(N_wvl, device=device, dtype=f64)
                M0, rhs0, _ = _system(zero)
                f0 = _least_squares(M0, rhs0)
                factor, info = torch.linalg.cholesky_ex(M0)
                R = torch.cholesky_solve(AWG, factor)
                if (info != 0).any(): # minimum-norm solution
                    R[info != 0] = torch.linalg.lstsq(M0[info != 0].cpu(), AWG[info != 0].cpu(), driver='gelsd').solution.to(R)
                R = _sanitize(R, "response of the fluxes to the background map")

                node_images = (gy[:, None, :, None] * gx[None, :, None, :]).reshape(K, -1)[:, between] # [K, N_pixels]
                Q = torch.empty(N_wvl, between.numel(), K, device=device, dtype=dtype)
                for k in range(K):
                    Q[:, :, k] = (node_images[k] - _field(R[:, :, k]).reshape(N_wvl, -1)[:, between]).to(dtype)
                del node_images

                # Second differences of the grid of nodes along both axes
                grid = torch.arange(K, device=device).view(my, mx)
                rows = [torch.stack([a.reshape(-1), b.reshape(-1), c.reshape(-1)], dim=-1)
                        for a, b, c in ((grid[:-2], grid[1:-1], grid[2:]), (grid[:, :-2], grid[:, 1:-1], grid[:, 2:]))]
                rows = torch.cat(rows)
                C = torch.zeros(len(rows), K, device=device, dtype=f64)
                C.scatter_(1, rows, torch.tensor([1.0, -2.0, 1.0], device=device, dtype=f64).expand(len(rows), 3))
                penalty = smoothness * (C.T @ C)
                eye, eps = torch.eye(K, device=device, dtype=f64), torch.finfo(dtype).eps

                def _between(image): # [N_wvl, N_pixels] of the pixels between the sources
                    return image.reshape(N_wvl, -1)[:, between].to(f64)

                def _nodes_step(residual, nodes):
                    """ δ [N_wvl, K] that minimizes Σ|residual − Q·δ| over the fitted pixels plus the curvature penalty of nodes + δ,
                        and the robust scatter of the residual [N_wvl] """
                    δ, scatter = torch.zeros_like(nodes), torch.zeros(N_wvl, device=device, dtype=f64)
                    for l in range(N_wvl):
                        Q_l, r_l = (Q[l], residual[l]) if fitted is None else (Q[l][fitted[l]], residual[l][fitted[l]])
                        if r_l.numel() == 0:
                            continue
                        Q_l = Q_l.to(f64)
                        scatter[l] = 1.4826 * (r_l - r_l.median()).abs().median() + eps
                        step = torch.zeros(K, device=device, dtype=f64)
                        for _ in range(50):
                            w_l    = 1.0 / (r_l - Q_l @ step).abs().clamp(min=0.02 * scatter[l]) # least absolute residuals
                            normal = Q_l.T @ (Q_l * w_l.unsqueeze(-1))
                            level  = normal.diagonal().mean()
                            new    = torch.linalg.solve(normal + level * (penalty + 1e-9 * eye), Q_l.T @ (w_l * r_l) - level * (penalty @ nodes[l]))
                            moved, step = (new - step).abs().max(), new
                            if moved < 1e-4 * scatter[l]:
                                break
                        δ[l] = step
                    return _sanitize(δ, "nodes of the background map"), scatter

                nodes, scatter = _nodes_step(_between(data_cube - _field(f0)), torch.zeros(N_wvl, K, device=device, dtype=f64))
                tolerance = 1e-3 * scatter + eps
                w64 = None if weights is None else weights.to(f64)

            N_passes = max(int(bg_passes), 1) if solver != 'linear' else 1
            for i in range(N_passes):
                with torch.no_grad():
                    image = torch.matmul(gy.T, nodes.view(N_wvl, my, mx) @ gx) # [N_wvl, H, W]
                    left  = (data_cube.to(f64) - image).pow(2)
                    const = (left if w64 is None else left * w64).sum(dim=(-2, -1))
                    del left
                spectrum, _ = _solve(zero, (torch.einsum('lsk,lk->ls', AWG, nodes), const))
                with torch.no_grad():
                    I_src = _field(spectrum)
                    if i == N_passes - 1:
                        break
                    δ, _ = _nodes_step(_between(data_cube - I_src - image.to(dtype)), nodes)
                    if (δ.abs().amax(dim=-1) <= tolerance).all():
                        break
                    nodes = nodes + δ

            with torch.no_grad():
                inside = image.reshape(N_wvl, -1) if w64 is None else torch.where(w64.reshape(N_wvl, -1) > 0, image.reshape(N_wvl, -1), torch.full((), float('nan'), device=device, dtype=f64))
                level  = torch.nan_to_num(torch.nanmedian(inside, dim=-1).values, nan=0.0) # [N_wvl]
                structure = (nodes.view(N_wvl, my, mx) - level.view(-1, 1, 1)).to(dtype)
                return _sanitize(I_src + image.to(dtype), "Simulated field"), spectrum.to(dtype), level.to(dtype), structure

        # ======================== Robust background ========================
        # The fluxes are linear in a fixed background: spectrum(bg) = f0 − bg·g, g the fluxes that fit a constant image of 1. On the
        # pixels between the sources the residual is then r0 − bg·q, with r0 = data − sources(f0) and q = 1 − sources(g): its median
        # is brought to zero. This is the background of the linear solver, whose fluxes are clipped at zero afterwards (the residual
        # of the clipped fluxes is not used: the neighbours of a clipped source keep the flux that compensated its negative one, and
        # the background would follow that excess, 1 count too low at 485 nm for the single channels of an ω Cen cube).
        # The non-linear solver fits the fluxes under the constraint, which bends the linear relation a little: the solve is repeated
        # from that background, corrected by the median it leaves, until that is negligible.
        with torch.no_grad():
            between = torch.as_tensor(bg_mask, device=device).bool().reshape(-1).nonzero().squeeze(-1)
            if between.numel() == 0:
                raise ValueError("bg_mask selects no pixel: the robust background needs pixels between the sources.")
            fitted = None if weights is None else weights.reshape(N_wvl, -1)[:, between] > 0
            nan    = torch.full((), float('nan'), device=device, dtype=torch.float64)

            def _between(image): # [N_wvl, N_pixels] the pixels between the sources, NaN where they do not take part in the fit
                values = image.reshape(N_wvl, -1)[:, between].double()
                return values if fitted is None else torch.where(fitted, values, nan)

            nanmedian = lambda values: torch.nanmedian(values, dim=-1).values # [N_wvl]

            def clipped_mean(values):
                """ [N_wvl] the mean of the values within 3 σ of it (NaN left out), from their median and robust scatter """
                centre = nanmedian(values).unsqueeze(-1)
                spread = 1.4826 * nanmedian((values - centre).abs()).unsqueeze(-1)
                for _ in range(5):
                    kept   = torch.where((values - centre).abs() <= 3 * spread, values, nan) # NaN stay NaN
                    centre = torch.nan_to_num(torch.nanmean(kept, dim=-1, keepdim=True), nan=0.0)
                    spread = torch.nan_to_num(torch.nanmean((kept - centre).pow(2), dim=-1, keepdim=True).sqrt(), nan=0.0)
                return centre.squeeze(-1)

            # Without the reference the residual holds the light the model leaves, skewed: its median. With it, what is left is
            # noise, and the fluxes are linear in the data: its mean (clipped, for the outliers), which the slices of a bin and
            # their average share. The median of the noise of a single slice lies 0.04-0.07 counts under its mean (ω Cen, .303)
            median = nanmedian if bg_reference is None else clipped_mean

            M0, rhs0, _ = _system(torch.zeros(N_wvl, device=device, dtype=torch.float64))
            f0, g = _least_squares(M0, rhs0), _least_squares(M0, M_all[:, :-1, -1])
            reference = 0.0 if bg_reference is None else _tensor(bg_reference, "bg_reference")
            r0, q = _between(data_cube - _field(f0) - reference), _between(1.0 - _field(g))
            slope = torch.nan_to_num(nanmedian(q), nan=1.0).clamp(min=0.1) # of the median of the residual with the background
            scale = torch.nan_to_num(nanmedian((r0 - nanmedian(r0).view(-1, 1)).abs()), nan=0.0) * 1.4826 # robust scatter of the residual
            tolerance = 1e-3 * scale + torch.finfo(dtype).eps

            bg = torch.zeros(N_wvl, device=device, dtype=torch.float64)
            for _ in range(100):
                left = torch.nan_to_num(median(r0 - q * bg.view(-1, 1)), nan=0.0)
                bg   = bg + left / slope
                if (left.abs() <= 0.1 * tolerance).all():
                    break
            del r0, q

        # The constant above is the one of fluxes free to be negative. The non-linear solver keeps them positive in the fit, so its
        # constant is brought back by passes of flux solves. The linear solver only clips its fluxes afterwards and keeps the constant
        # of the free fit, which is what the slices of a bin share with their average: re-centred on the clipped fluxes of noisy
        # slices (half of the faint sources at zero) it comes out lower than the one of the binned slices (by 0.18 counts at 485 nm,
        # ω Cen .303)
        N_passes = max(int(bg_passes), 1) if solver != 'linear' else 1
        for i in range(N_passes):
            spectrum, _ = _solve(bg)
            with torch.no_grad():
                I_src = _field(spectrum)
                left  = torch.nan_to_num(median(_between(data_cube - I_src - reference)), nan=0.0) - bg
                if i == N_passes - 1 or (left.abs() <= tolerance).all():
                    break
                bg = bg + left / slope

        with torch.no_grad():
            return _output(I_src, spectrum, bg)

    def disentangle_flux_batched(
        self,
        λ_batch_size  = 100,
        solver        = 'linear',
        n_iter        = 1000,
        verbose       = False,
        PSF_scale     = None,
        λ_stride      = None,
        **disentangle_kwargs
    ):
        """
        Disentangle source fluxes for all sources simultaneously, batching only
        over wavelengths. Simpler than the tiled approach: no spatial subdivision,
        one DisentangleFlux call per λ-batch over the entire field.

        PSFs for each λ-batch are simulated on-the-fly via
        PSFModelNFM.SimulateSpectralRange(Interpolated) so that only one batch of PSFs
        lives in memory at a time: λ_batch_size is reduced when the PSFs of all the sources
        at that many slices do not fit in the memory limit. With λ_stride > 1, the PSFs of every batch are those
        of the full-spectrum interpolated simulation: the batch simulates the nodes in it
        and the nearest node on either side (the ones at the batch boundaries are simulated
        by both neighbouring batches).

        Parameters
        ----------
        λ_batch_size  : int   - wavelength slices per DisentangleFlux call
        solver        : str   - 'linear' or 'nonlinear'
        n_iter        : int   - Adam iterations per λ-batch
        verbose       : bool  - show per-batch progress information
        PSF_scale     : [N_wvl_full] tensor or None - per-wavelength factor applied to the raw PSFs before the solve, e.g. to normalize
                        them to unit total flux (see _unit_flux_factor); the fluxes are then relative to the scaled PSFs
        λ_stride      : int or None - one PSF slice simulated per λ_stride slices, the others interpolated (None = self.λ_stride)
        **disentangle_kwargs  - forwarded verbatim to DisentangleFlux; a chromatic
            'pixel_weights' map ([N_wvl_full, H, W]) is sliced per λ-batch automatically,
            while a shared [H, W] map (or None) is passed through unchanged to every batch.

        Returns
        -------
        I_sim_full   : torch.Tensor [N_wvl_full, H, W]  on CPU
        fluxes_full  : torch.Tensor [N_wvl_full, N_src] on CPU
        bg_full      : torch.Tensor [N_wvl_full]        on CPU
        """
        
        # Clear GPU memory before starting the batch processing loop
        gc.collect()
        torch.cuda.empty_cache()
            
        srcs       = self.sources.select(None)   # all sources, full-field coords
        dtype      = self.PSF_model.dtype
        λ_full     = self.PSF_model.λ_full       # [N_wvl_full], in metres
        N_wvl_full = self.N_wvl_full
        H, W       = self.cube_full.shape[-2], self.cube_full.shape[-1]

        # The PSF stamps of a λ-batch stay on the device: as simulated, scaled and multiplied by the spectra. They get half of the memory
        stamps_per_slice = 3 * self.N_src * self.PSF_size**2 * torch.empty(0, dtype=dtype).element_size()
        λ_batch_size = max(min(λ_batch_size, int(0.5 * available_memory(self.device, self.memory_limit) / stamps_per_slice)), 1)
        disentangle_kwargs.setdefault('memory_limit', self.memory_limit)

        I_sim_full  = torch.zeros([N_wvl_full, H, W],       device='cpu', dtype=dtype)
        fluxes_full = torch.zeros([N_wvl_full, self.N_src], device='cpu', dtype=dtype)
        bg_full     = torch.zeros([N_wvl_full],             device='cpu', dtype=dtype)

        # Pulled out separately (rather than left inside **disentangle_kwargs) so a chromatic
        # map can be sliced consistently with data_batch on every iteration below.
        fixed_bg = disentangle_kwargs.pop('fixed_bg', None) # [N_wvl_full] or None, sliced per λ-batch as well
        # [N_wvl, my, mx] or None: nodes of the structure of a background map at the sparse wavelengths. Interpolated to the slices of
        # every λ-batch and subtracted from its data: the background solved here is the constant on top of it
        bg_structure = disentangle_kwargs.pop('bg_structure', None)
        # [N_wvl, H, W] or None: the residual of the field at the sparse wavelengths, interpolated to the slices of every λ-batch as
        # the bg_reference of disentangle_flux
        bg_reference = disentangle_kwargs.pop('bg_reference', None)
        if fixed_bg is not None:
            fixed_bg = torch.as_tensor(fixed_bg, dtype=dtype).flatten().expand(N_wvl_full)
        pixel_weights = disentangle_kwargs.pop('pixel_weights', None)
        if pixel_weights is not None:
            pixel_weights = pixel_weights if isinstance(pixel_weights, torch.Tensor) else torch.tensor(pixel_weights)
            pixel_weights = pixel_weights.to(dtype=dtype)
            if pixel_weights.ndim == 3:
                if pixel_weights.shape[0] != N_wvl_full:
                    raise ValueError(
                        f"Chromatic pixel_weights first dimension must be N_wvl_full={N_wvl_full}, "
                        f"got shape {tuple(pixel_weights.shape)}"
                    )
            elif pixel_weights.ndim != 2:
                raise ValueError(f"pixel_weights must be 2-D [H, W] or 3-D [N_wvl_full, H, W], got shape {tuple(pixel_weights.shape)}")

        for λ0 in tqdm(range(0, N_wvl_full, λ_batch_size), desc='Disentangling λ-batches'):
            λ1 = min(λ0 + λ_batch_size, N_wvl_full)

            # Simulate raw PSFs for this spectral sub-range on-the-fly
            PSFs_batch, _ = self._simulate_spectral_range(
                λ_min        = λ_full[λ0].item(),
                λ_max        = λ_full[λ1 - 1].item(),
                src_ids      = None,
                λ_batch_size = λ1 - λ0,
                sequential   = False,
                force_cpu    = False,
                verbose      = False,
                λ_stride     = λ_stride,
            )
            if PSF_scale is not None:
                PSFs_batch = PSFs_batch * PSF_scale[λ0:λ1].to(PSFs_batch).view(1, -1, 1, 1)
            data_batch = self.cube_full[λ0:λ1].to(self.device, non_blocking=True)
            if bg_structure is not None:
                nodes_batch = self._interpolate_sparse(bg_structure, np.asarray(self.λ_full, dtype=np.float64).ravel()[λ0:λ1])
                data_batch  = data_batch - self._render_map(nodes_batch.to(data_batch))
            reference_batch = None
            if bg_reference is not None:
                reference_batch = self._interpolate_sparse(bg_reference, np.asarray(self.λ_full, dtype=np.float64).ravel()[λ0:λ1]).to(data_batch)

            # Chromatic weights are sliced to match this λ-batch; a shared [H, W] map (or None)
            # is reused unchanged across all batches.
            if pixel_weights is None:
                weights_batch = None
            elif pixel_weights.ndim == 3:
                weights_batch = pixel_weights[λ0:λ1].to(self.device, non_blocking=True)
            else:
                weights_batch = pixel_weights.to(self.device, non_blocking=True)

            I_sim_batch, spec_batch, bg_batch = self.disentangle_flux(
                srcs,
                PSFs_batch,
                data_batch,
                solver        = solver,
                n_iter        = n_iter,
                verbose       = verbose,
                pixel_weights = weights_batch,
                fixed_bg      = None if fixed_bg is None else fixed_bg[λ0:λ1],
                bg_reference  = reference_batch,
                **disentangle_kwargs
            )

            I_sim_full [λ0:λ1] = I_sim_batch.cpu()
            fluxes_full[λ0:λ1] = spec_batch.cpu()
            bg_full    [λ0:λ1] = bg_batch.cpu()

            # NOTE: gc.collect() / torch.cuda.empty_cache() used to be called every iteration
            # here. They force a CUDA synchronization and walk the entire Python object graph;
            # with ~37 outer batches this dominated the wall-time of full-spectrum simulation.
            # The intermediate tensors go out of scope naturally at the next iteration.
            del PSFs_batch, data_batch, weights_batch, reference_batch, I_sim_batch, spec_batch, bg_batch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return I_sim_full, fluxes_full, bg_full


    def _between_sources_mask(self, min_radius=None, max_radius=None, border_margin=None, valid_only=True) -> torch.Tensor:
        """
        [H, W] bool, on the device of the OB: the pixels between the sources, where the background is measured. A disc is excluded
        around every source of the catalog, of min_radius [px] for the faintest ('peak_value') to max_radius for the brightest, with
        the logarithm of the flux in between; and a border of border_margin px of the frame. None: the values of background_mask.
        valid_only: only pixels of the valid field.
        """
        self._ensure_sources()
        settings = self.background_mask
        min_radius    = settings['min_radius']    if min_radius    is None else min_radius
        max_radius    = settings['max_radius']    if max_radius    is None else max_radius
        border_margin = settings['border_margin'] if border_margin is None else border_margin

        H, W   = self.cube_sparse.shape[-2:]
        device = self.cube_sparse.device
        positions  = self.sources.table[['x_peak', 'y_peak']].to_numpy(dtype=float)
        log_fluxes = np.log10(np.clip(self.sources.table['peak_value'].to_numpy(dtype=float), 1e-10, None))
        radii = min_radius + (log_fluxes - log_fluxes.min()) / (np.ptp(log_fluxes) + 1e-10) * (max_radius - min_radius)

        y_grid, x_grid = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
        excluded = torch.zeros(H, W, dtype=torch.bool, device=device)
        for (x_src, y_src), r in zip(positions, radii):
            excluded |= (x_grid - x_src) ** 2 + (y_grid - y_src) ** 2 <= r ** 2
        excluded |= (x_grid < border_margin) | (x_grid >= W - border_margin) | (y_grid < border_margin) | (y_grid >= H - border_margin)

        between = ~excluded
        if valid_only:
            between &= self.valid_mask.squeeze().to(device) > 0
        return between


    def _background_pixels(self) -> torch.Tensor:
        """
        The pixels the robust background is measured on (see _between_sources_mask and background_mask). When the discs around the
        sources leave too few of them (fewer than 100), the discs are dropped, then the border: the valid field.
        """
        for relaxed in ({}, {'min_radius': 0, 'max_radius': 0}, {'min_radius': 0, 'max_radius': 0, 'border_margin': 0}):
            between = self._between_sources_mask(**relaxed)
            if int(between.sum()) >= 100:
                if relaxed:
                    warnings.warn("Too few pixels are left between the sources to measure the background (background_mask): it is "
                                  "measured on the valid field" + ("" if 'border_margin' in relaxed else " without its border") + ".")
                return between
        raise ValueError("The valid field has too few pixels to measure the background.")


    def ExtractBackgroundFromResidue(self, residue, min_radius=2, max_radius=14, border_margin=15, regime='mean', show=False):
        """
        Estimate a per-wavelength background level from the residue cube by
        averaging over pixels that are not contaminated by sources or borders.

        Works on both the sparse cube (N_wvl slices) and the full cube (~4 K
        slices) without copying the input tensor — only a small 2-D boolean
        mask and a 1-D pixel-index vector are allocated.

        Parameters
        ----------
        residue      : torch.Tensor [N_λ, H, W]
            Residue cube (data - model).  Not modified in place.
        min_radius   : float
            Minimum masking radius around faint sources, in pixels.
        max_radius   : float
            Maximum masking radius around bright sources, in pixels.
        border_margin : int
            Width of the border strip to exclude, in pixels.
        show         : bool
            If True, display a diagnostic image of the masked residue sum.

        Returns
        -------
        bg : torch.Tensor [N_λ, 1, 1]
            Mean background per wavelength slice, ready to broadcast over (H, W).
        """
        N_λ, H, W = residue.shape
        device     = residue.device
        mask = ~self._between_sources_mask(min_radius, max_radius, border_margin, valid_only=False).to(device) # True = exclude

        # valid pixel indices as a 1-D flat index — allocated once, reused for all λ
        valid_idx = (~mask).flatten().nonzero(as_tuple=True)[0]  # [N_valid]

        if valid_idx.numel() == 0:
            raise RuntimeError("ExtractBackgroundFromResidue: no unmasked pixels remain. "
                               "Try reducing min_radius or border_margin.")

        # ---- background estimate: mean over valid pixels per λ, no copy -----
        # residue[:, valid_pixels] gathers only the unmasked columns — O(N_λ * N_valid)
        # instead of O(N_λ * H * W) for a full clone.
        residue_flat  = residue.view(N_λ, H * W) # view, no copy
        
        if regime == 'mean':
            bg_vals = residue_flat[:, valid_idx].mean(dim=-1)  # [N_λ]
        elif regime == 'median':
            bg_vals = residue_flat[:, valid_idx].median(dim=-1).values  # [N_λ]
        else:
            raise ValueError(f"Invalid regime '{regime}'. Must be 'mean' or 'median'.")

        if show:
            display_norm = LogNorm(vmin=1, vmax=float(self.cube_sparse.sum(dim=0).max()))
            masked_sum   = residue.sum(dim=0).clone()
            masked_sum[mask] = 0.0
            plt.figure()
            plt.imshow(masked_sum.cpu(), origin='lower', norm=display_norm, cmap='inferno')
            plt.title('Background mask (sources + border excluded)')
            plt.axis('off')
            plt.show()

        return bg_vals.view(N_λ, 1, 1)


    def PlotSourceSpectra(self, src_ids=None, title='Sources spectra', show_sparse=False, plot_residual=False, smooth_kernel=None, figsize=(10, 6),
                          legend_max=12):
        """
            Plots the spectra of the sources: the disentangled spectra once SimulateField() has run, the approximate PSF-core estimates
            before that (with a warning).

            Parameters
            ----------
            src_ids : ID, name, a list of them, or None
                Sources to plot. If None, plots all sources.
            title : str
                Plot title.
            show_sparse : bool
                Whether to show the sparse wavelength samples as dots on the lines (off by default). The legend has one entry per
                source, labelled with its name or ID, drawn as its line (with a dot when show_sparse).
            plot_residual : bool
                Whether to plot residual spectra instead of the original spectra (not implemented yet).
            smooth_kernel : int or None
                Boxcar smoothing kernel size for full spectra visualization.
            figsize : tuple
                Figure size (width, height) in inches.
            legend_max : int or None
                The most sources listed in the legend: with more, it lists the brightest ones (median flux over the spectrum), brightest
                first, under the title "<legend_max> brightest of <N>" (e.g. in a crowded field). None lists every source.
        """
        if plot_residual:
            raise NotImplementedError("Residual spectra plotting is not properly implemented yet.")

        from astropy.convolution import convolve, Box1DKernel

        self._ensure_sources()
        ids = self._resolve_ids(src_ids)
        positions = self._positions(ids)
        src_spectra_full,   λ_full,   _ = self._spectra(positions, full=True)
        src_spectra_sparse, λ_sparse, _ = self._spectra(positions, full=False, warn=False)

        N = len(ids)
        colors = generate_random_colors(N)

        show_smooth = smooth_kernel is not None and smooth_kernel > 1

        plt.figure(figsize=figsize)

        vmin = min(src_spectra_full.min().item(), src_spectra_sparse.min().item() if show_sparse else float('inf'))

        legend_handles = [] # one per source: its line, with a dot when the sparse samples are shown
        for i, ID in enumerate(ids):
            plt.plot(λ_full, src_spectra_full[i], linewidth=0.25, alpha=(0.5 if show_smooth else 0.8), color=colors[i])

            if show_sparse:
                plt.scatter(λ_sparse, src_spectra_sparse[i].numpy(), color=colors[i], marker='o', s=30, alpha=1.0)
            if show_smooth:
                spectrum_smooth = convolve(src_spectra_full[i].numpy(), Box1DKernel(smooth_kernel), boundary='extend')
                plt.plot(λ_full, spectrum_smooth, linewidth=0.65, alpha=1, color=colors[i])

            legend_handles.append(Line2D([], [], color=colors[i], linewidth=1.5, marker='o' if show_sparse else None, markersize=5,
                                        label=self._label(ID)))

        plt.axhline(0, color='gray', linewidth=0.8)

        plt.xlabel('Wavelength, [nm]')
        plt.xlim(λ_full.min(), λ_full.max())
        plt.ylim(vmin, None)
        plt.ylabel(r'Flux, [ $10^{-20} \frac{erg} {s \, \cdot \, cm^2 \, \cdot \, Å} ]$')
        plt.title(title)

        # A crowded field (hundreds of sources) lists only its brightest sources, so that the legend does not grow down the figure
        if legend_max is not None and N > legend_max:
            brightness = torch.nan_to_num(torch.as_tensor(src_spectra_full).float().nanmedian(dim=-1).values, nan=-np.inf)
            brightest  = torch.argsort(brightness, descending=True)[:legend_max].tolist()
            plt.legend(handles=[legend_handles[i] for i in brightest], title=f'{legend_max} brightest of {N}', fontsize='small')
        elif N > 0:
            plt.legend(handles=legend_handles)

        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


    def PlotStrehlRatio(self):
        self._ensure_model()
        Strehls_per_λ = self.PSF_model.ComputeStrehl()

        plt.title('Strehl ratio vs. λ (for the 1st source)')
        plt.plot(self.λ_sparse, 100.0 * Strehls_per_λ.flatten().cpu())
        plt.ylabel('Strehl ratio, [%]')
        plt.xlabel('Wavelength, [nm]')
        plt.grid()
        plt.show()


    def DisplaySimulation(self, plot_profiles=True, full_spectrum=False, cmap=None, focus_on_src=None, zoom_in=False) -> None:
        """
        Renders the data, the simulation and the residual side by side, optionally with the radial profiles of the sources. The model
        field carries no background (SimulateField solves it separately), so the background is subtracted from the data in every panel
        and in the profiles. Simulates the field first if it is not simulated yet. The three panels, the zooms and DisplayField share one
        rendering and intensity mapping per spectral regime (see display), so their colours and brightness can be compared.

        focus_on_src: the ID or name of a source to zoom on (its PSF stamp); None shows the whole valid field, or with zoom_in the region
        of all the sources (see _sources_ROI).
        """
        self._ensure_model()
        regime = 'full' if full_spectrum else 'sparse'
        data_  = self.cube_full if full_spectrum else self.cube_sparse
        model_ = self._simulated(full_spectrum)
        mask_  = self.valid_mask

        if focus_on_src is not None:
            ID = self._resolve_ids(focus_on_src)[0]
            (y0, y1), (x0, x1) = self.sources.slices_global[self._positions([ID])[0]]
            ROI_ = (Ellipsis, slice(y0, y1), slice(x0, x1))
        else:
            ROI_ = self._sources_ROI() if zoom_in else self.ROI_plot

        display_kwargs = self._display_kwargs(regime, cmap) # the mapping of the whole valid field, also for a zoom

        # Cropped before anything else: the full cube takes several GB
        bg_    = self._display_background(regime).to(data_.device) # [N_λ, 1, 1], or [N_λ, H, W] for a background map
        data_c = data_[ROI_] - (bg_ if bg_.shape[-1] == 1 else bg_[ROI_])
        diff_c = (data_c - model_[ROI_].to(data_.device)) * mask_[ROI_].to(data_.device)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for ax, arr, title, absolute in zip(axes, [data_c, model_[ROI_], diff_c], ['Data − background', 'Model', 'abs(Residual)'], [False, False, True]):
            DisplaySpectralCube(arr, title=title, absolute=absolute, show=False, ax=ax, **display_kwargs)

        plt.tight_layout()
        plt.show()
        del data_c, diff_c

        if plot_profiles:
            m_ = self.mask_full if full_spectrum else 1.0
            PlotSourcesProfiles((data_ - bg_) * m_, model_.to(data_.device) * m_, self.sources.table, radius=16, title=f'Source radial profiles ({regime})')


    @staticmethod
    def _tree_to(obj, device: "str | torch.device" = 'cpu'):
        """
        Recursively detach/clone tensors in a nested dict/list/tuple structure and move them
        to 'device'; non-tensor leaves (DataFrames, ndarrays, scalars, ...) are deep-copied.
        'None' passes through unchanged. Used to make OB state (SaveState/LoadState) portable.
        """
        if obj is None:
            return None
        if torch.is_tensor(obj):
            return obj.detach().to(device).clone()
        if isinstance(obj, dict):
            return {k: MUSEObservation._tree_to(v, device) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(MUSEObservation._tree_to(v, device) for v in obj)
        
        return deepcopy(obj)


    # ------------------------------------------------------------------------------------------------------------------------------------
    # State of the OB: saved and restored between sessions
    # ------------------------------------------------------------------------------------------------------------------------------------
    # 7: parameters only: the spectra and the backgrounds are no longer stored, LoadState disentangles them again from the cubes
    # 6: settings, spectra, backgrounds and calibrator prediction stored; the source images are extracted again from the cube
    STATE_FORMAT = 7

    @property
    def state_path(self) -> Optional[Path]:
        """ Where SaveState() writes the state of the OB and LoadState() reads it by default: next to the OB cache (cache_path), as
            <cache name>_state.pth. None without a cache path. """
        if self.cache_path is None:
            return None
        cache = Path(self.cache_path)
        return cache.with_name(cache.stem + '_state.pth')


    @staticmethod
    def _sha256(path) -> Optional[str]:
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return None


    @staticmethod
    def _tiptorch_version() -> str:
        try:
            from tiptorch import __version__
            return str(__version__)
        except Exception:
            return 'unknown'


    def _settings(self) -> dict:
        """ The settings of the OB: SaveState stores them, LoadState restores them (see _apply_settings). """
        display = self.__dict__.get('_display')
        return {
            'PSF_size':           self.PSF_size,
            'model_type':         self.model_type,
            'bad_voxels':         deepcopy(self.bad_voxel_params), # None: no detection
            'λ_stride':           self.λ_stride,
            'λ_batch_size':       self.λ_batch_size,
            'faint_NGS_jitter':   self.faint_NGS_jitter,
            'max_nan_fraction':   self.max_nan_fraction,
            'flux_core_radius':   self.flux_core_radius,
            'suppress_bump_flag': self.suppress_bump_flag,
            'suppress_LO_flag':   self.suppress_LO_flag,
            'background_method':  self.background_method,
            'background_mask':    dict(self.background_mask),
            'background_map':     dict(self.background_map),
            'background_floor':   None if self._background_floor is None else self._background_floor.detach().cpu(),
            # Only when edited: untouched settings follow the defaults of the TipTorch version that loads the state
            'display': deepcopy(display) if display is not None and display != self.__dict__.get('_display_base') else None,
        }


    def _apply_settings(self, settings: dict) -> None:
        """ Restores the settings of a state. bad_voxels act when the cube is loaded: they are compared, not applied. """
        as_argument = lambda params: False if params is None else (True if params == {} else params)
        saved_bad_voxels = settings.get('bad_voxels', self.bad_voxel_params)
        if saved_bad_voxels != self.bad_voxel_params:
            warnings.warn(f"The state was saved with bad_voxels={as_argument(saved_bad_voxels)!r}, this OB is loaded with "
                          f"bad_voxels={as_argument(self.bad_voxel_params)!r}: the bad voxels found in the cube differ, and so may the "
                          f"results. To reproduce them, load the OB with MUSEObservation(..., bad_voxels={as_argument(saved_bad_voxels)!r}).")

        self.PSF_size           = settings.get('PSF_size', self.PSF_size)
        self.model_type         = settings.get('model_type', self.model_type)
        self.λ_stride           = settings.get('λ_stride', self.λ_stride)
        self.λ_batch_size       = settings.get('λ_batch_size', self.λ_batch_size)
        self.faint_NGS_jitter   = settings.get('faint_NGS_jitter', self.faint_NGS_jitter)
        self.max_nan_fraction   = settings.get('max_nan_fraction', self.max_nan_fraction)
        self.flux_core_radius   = settings.get('flux_core_radius', self.flux_core_radius)
        self.N_core_pixels      = (self.flux_core_radius * 2 + 1) ** 2
        self.suppress_bump_flag = settings.get('suppress_bump_flag', self.suppress_bump_flag)
        self.suppress_LO_flag   = settings.get('suppress_LO_flag', self.suppress_LO_flag)
        # States saved before the robust background (2026-12-11) were disentangled with the least-squares one: they keep it
        self.background_method  = settings.get('background_method', 'lsq')
        if 'background_method' not in settings and self.verbose:
            print("This state was saved with the least-squares background: ob.background_method is set to 'lsq' to reproduce it "
                  "(a new OB uses 'median', see SimulateField).")
        self.background_mask    = dict(settings.get('background_mask', self.background_mask))
        self.background_map     = dict(settings.get('background_map', self.background_map))
        if 'background_floor' in settings: # older states without this setting keep the automatic estimate
            self.background_floor = settings['background_floor']
        self.model_config['sensor_science']['FieldOfView'] = self.PSF_size
        if settings.get('display') is not None:
            self._display, self._display_base = deepcopy(settings['display']), deepcopy(DISPLAY_DEFAULTS)
            self.__dict__.pop('_display_mappings', None)


    def SaveState(self, path=None, **metadata) -> Path:
        """
        Saves the parameters that reproduce the results of this OB in a later session, restored by LoadState():

        - the settings of the OB: PSF_size, model_type, bad_voxels, λ_stride, faint_NGS_jitter, max_nan_fraction, display, ...;
        - the sources: the catalog (IDs, names, positions, weights) and the hot pixels found by DetectSources();
        - the PSF model: its parameters (calibrator prediction and fits), the calibrator prediction alone (PSF_prediction), the fit
          history, the faint-NGS jitter and the calibrator bundle it was built with (path and checksum, not its weights);
        - which spectra were disentangled with this model (sparse, full) and with which λ_stride, and bg_prior.

        Nothing computed from the data is stored, so the state stays small (tens of kB, whatever the number of sources and of spectral
        slices). The cubes stay in their files; LoadState() extracts the images of the sources, the bad voxels and the QC mask from them
        again, and disentangles the spectra and the backgrounds again with the saved PSF model, which also simulates the fields.

        path: the file to write, state_path by default: next to the OB cache, <cache name>_state.pth, where LoadState() looks for it.
        **metadata: anything to keep with the state (notes, ...), stored under state['metadata'].

        Returns the path of the state.
        """
        path = Path(path) if path is not None else self.state_path
        if path is None:
            raise ValueError("This OB has no cache_path to save the state next to: give the path of the state.")
        self._ensure_sources()
        cpu = lambda value: self._tree_to(value, 'cpu')
        name = lambda file: Path(file).name if file is not None else None

        model = None
        if self.PSF_model is not None:
            model = {
                'class':               type(self.PSF_model).__name__,
                'PSF_model':           self.PSF_model.save(cpu=True), # its parameters and the config it was built with
                'sources':             deepcopy(self._model_sources), # the sources it was built for
                'prediction':          cpu(self.PSF_prediction),
                'fit_history':         deepcopy(self.fit_history),
                'NGS_jitter':          float(self.NGS_jitter),
                'stamp_fraction_ctrl': cpu(self.stamp_fraction_ctrl),
                'calibrator':          None if self._calibrator_path is None else
                                       {'path': str(self._calibrator_path), 'sha256': self._sha256(self._calibrator_path)},
            }

        state = {
            'format_version': self.STATE_FORMAT,
            'saved':          datetime.now().isoformat(timespec='seconds'),
            'tiptorch':       self._tiptorch_version(),
            'files':          {'raw': name(self.raw_path), 'cube': name(self.cube_path), 'cache': name(self.cache_path)},
            'settings':       self._settings(),
            'sources': {
                'catalog':             deepcopy(self.sources_table),
                'next_source_id':      self._next_source_id,
                'hot_pixel_table':     deepcopy(self.hot_pixel_table),
            },
            # The spectra and the backgrounds themselves are not stored: LoadState disentangles them again in these regimes
            'spectra': {
                'disentangled': dict(self._disentangled), # with the current PSF model and sources, per spectral regime
                'λ_stride':     self._λ_stride_spectra,   # of the PSFs the full spectra were disentangled with
                'bg_prior':     cpu(self.bg_prior),
            },
            'model':    model,
            'metadata': metadata,
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)
        if self.verbose:
            print(f"OB state saved -> {path}")
        return path


    def LoadState(self, path=None, device=None, recompute: bool = True) -> "MUSEObservation":
        """
        Restores a state saved by SaveState() onto this OB, loaded from the same files:

            ob = MUSEObservation(raw_path, cube_path, cache_path)
            ob.LoadState()  # from state_path, next to the cache; or ob.LoadState(path)

        The settings of the state replace those given to the constructor, except bad_voxels, which act when the cube is loaded (a warning
        tells when they differ). The sources are extracted again from the cube with the saved catalog and the PSF model comes back as it
        was saved. The state holds no spectra: where the saving session had disentangled them with this model (sparse, full), they are
        disentangled again from the cube, as SimulateField() does, with the backgrounds and the simulated fields. GetSpectra, GetPSFs and
        Export then give the results of the session that saved the state (the same values on the same machine, up to the float rounding
        of the solve on another one). The full spectrum takes as long as it took in that session (a few seconds for a handful of
        sources). The calibrator bundle is loaded only if needed (InitSimulation, FineTuneCalibrator, a model built for new sources); a
        warning tells when it changed since the state was saved.

        path: the state file, state_path by default. device: where the restored tensors go, the OB's device by default.
        recompute: False restores the parameters only and leaves the spectra to SimulateField(), e.g. for a large field when only the
        PSFs are needed.
        Returns the OB.
        """
        path = Path(path) if path is not None else self.state_path
        if path is None or not path.is_file():
            raise FileNotFoundError(f"No saved state at {path}: save one with ob.SaveState() first.")
        state  = torch.load(path, map_location='cpu', weights_only=False)
        device = torch.device(device) if device is not None else torch.device(self.device)
        if state.get('format_version', 0) < 6:
            return self._load_state_v5(state, device)

        files   = state.get('files', {})
        current = {'raw': self.raw_path, 'cube': self.cube_path}
        differ  = [f"{kind} file {files[kind]} (this OB: {Path(current[kind]).name})" for kind in ('cube', 'raw')
                   if files.get(kind) and current[kind] is not None and files[kind] != Path(current[kind]).name]
        if differ:
            warnings.warn(f"The state {path.name} was saved for another observation: {'; '.join(differ)}.")

        self._apply_settings(state['settings'])

        # The sources: extracted again from the cube with the saved catalog (their images and the QC mask), then the saved spectra
        sources = state['sources']
        self.sources, self.PSF_model, self.mask_full = None, None, None
        self.hot_pixel_table = deepcopy(sources['hot_pixel_table'])
        self.sources_table   = deepcopy(sources['catalog'])
        self.ExtractSources(verbose=False)
        if self.sources_table.index.tolist() != sources['catalog'].index.tolist():
            lost = sorted(set(sources['catalog'].index) - set(self.sources_table.index))
            raise ValueError(f"The sources {lost} of the state {path.name} could not be extracted from this cube: is it the cube the state "
                             f"was saved for?")
        self.sources_table   = deepcopy(sources['catalog']) # as saved, names and weights included
        self._next_source_id = sources['next_source_id']
        for name in ('spectra_sparse', 'spectra_sparse_true', 'spectra_full', 'spectra_full_true'):
            if sources.get(name) is not None: # format 6 only; the full spectra stay on CPU, as in the rest of the pipeline
                setattr(self.sources, name, self._tree_to(sources[name], 'cpu' if 'full' in name else device))

        # The PSF model
        model = state['model']
        self.PSF_model, self.calibrator, self._calibrator_path = None, None, None
        self._model_sources, self.fit_history, self.PSF_prediction = None, [], None
        self.NGS_jitter, self.stamp_fraction_ctrl = 0.0, None
        if model is not None:
            if model['class'] == 'MoffatPSFModelNFM':
                self.PSF_model = MoffatPSFModelNFM.load(model['PSF_model'], device=device)
            else:
                self.PSF_model = PSFModelNFM.load(model['PSF_model'], device=device, config=self.model_config)
                if model['PSF_model'].get('config') is not None: # with what InitSimulation set: the sources, the sparse wavelengths, ...
                    self.model_config = self._tree_to(model['PSF_model']['config'], device)
            self.model_config['sensor_science']['FieldOfView'] = self.PSF_size
            self._model_sources      = deepcopy(model['sources'])
            self.fit_history         = deepcopy(model['fit_history'])
            self.PSF_prediction      = self._tree_to(model['prediction'], 'cpu')
            self.NGS_jitter          = model['NGS_jitter'] # the parameters of the model include it
            self.stamp_fraction_ctrl = self._tree_to(model['stamp_fraction_ctrl'], device)
            if model['calibrator'] is not None:
                self._calibrator_path = self._find_calibrator(model['calibrator'])

        spectra = state['spectra']
        self.bg_prior = self._tree_to(spectra['bg_prior'], device)
        self.simulated_sparse, self.simulated_full = None, None
        if self.verbose:
            print(f"OB state restored <- {path} (saved {state.get('saved', '?')})")

        if 'background_sparse' in spectra:
            # Format 6: the spectra and the backgrounds as saved; the fields are rendered from them on first use (_simulated)
            self._disentangled     = dict(spectra['disentangled'])
            self._λ_stride_spectra = spectra['λ_stride']
            self.background_sparse = self._tree_to(spectra['background_sparse'], device)
            self.background_full   = self._tree_to(spectra['background_full'], 'cpu')
            self._refresh_background()
            return self

        # The spectra, the backgrounds and the fields: disentangled again from the cubes where the saving session had them
        self._disentangled, self._λ_stride_spectra = {'sparse': False, 'full': False}, None
        regimes = [regime for regime in ('sparse', 'full') if spectra['disentangled'].get(regime)] if self.PSF_model is not None else []
        if regimes and not recompute:
            if self.verbose:
                calls = ', '.join('SimulateField(' + ('full_spectrum=True' if regime == 'full' else '') + ')' for regime in regimes)
                print(f"The spectra are not disentangled (recompute=False): run {calls} for them.")
            return self
        for regime in regimes:
            if self.verbose:
                print(f"Disentangling the {regime} spectra again from the cube...")
            self.SimulateField(full_spectrum=regime == 'full', λ_stride=spectra['λ_stride'] if regime == 'full' else None)
        return self


    def _find_calibrator(self, record: dict) -> Optional[Path]:
        """ The calibrator bundle of a state: its saved path, else the bundle of the same name in the installed resources (another
            machine or cache folder). Warns when it is missing or has changed. """
        saved = Path(record['path'])
        path  = next((p for p in (saved, WEIGHTS_FOLDER / saved.parent.name / saved.name) if p.is_file()), None)
        if path is None:
            warnings.warn(f"The calibrator bundle of this state is not found ({saved}). The restored PSF model does not need it; "
                          f"InitSimulation() and a model built for new sources use the installed bundle instead.")
        elif record.get('sha256') and self._sha256(path) != record['sha256']:
            warnings.warn(f"The calibrator bundle {path.name} has changed since this state was saved (updated resources?). The restored PSF "
                          f"model does not need it, but InitSimulation() would start from the prediction of the new bundle; the one of the "
                          f"state is in ob.PSF_prediction.")
        return path


    def _simulated(self, full: bool) -> torch.Tensor:
        """
        The simulated field of a spectral regime, without background. When there is none (a state of format 6), it is rendered from the
        disentangled spectra if they are up to date (the field SimulateField made with them); otherwise SimulateField simulates the
        field and disentangles the spectra.
        """
        simulated = self.simulated_full if full else self.simulated_sparse
        if simulated is None:
            regime = 'full' if full else 'sparse'
            if self._disentangled[regime]:
                self.SimulateField(full_spectrum=full, disentangle_spectra=False, λ_stride=self._λ_stride_spectra if full else None)
            else:
                if self.verbose:
                    print(f"No {regime}-spectrum simulation yet, simulating now...")
                self.SimulateField(full_spectrum=full)
            simulated = self.simulated_full if full else self.simulated_sparse
        return simulated


    def _load_state_v5(self, state: dict, device: torch.device) -> "MUSEObservation":
        """ Restores a state of the formats up to 5 (saved before the settings and the backgrounds were stored). """
        self.PSF_size = state.get('PSF_size', self.PSF_size)
        self.flux_core_radius = state.get('flux_core_radius', self.flux_core_radius)
        self.N_core_pixels = (self.flux_core_radius * 2 + 1) ** 2
        self.suppress_bump_flag = state.get('suppress_bump_flag', self.suppress_bump_flag)
        self.suppress_LO_flag   = state.get('suppress_LO_flag', self.suppress_LO_flag)
        self.bg_prior = self._tree_to(state.get('bg_prior'), device)
        self.hot_pixel_table = deepcopy(state.get('hot_pixel_table'))

        # Restore sources & spectra exactly as saved (never recomputed), re-using SourcesData's own (de)serialization
        self.sources = SourcesData.load(state['sources'], device=device)
        if 'ID' not in self.sources.table.columns: # states saved before the stable IDs: the IDs were the positions
            self.sources.table['ID'] = self.sources.table['src_id'].to_numpy()
        self._next_source_id = state.get('next_source_id', 0)
        self.sources_table = deepcopy(state['sources_table'])
        self.sources.table['name'] = self.sources_table['name'].to_numpy() if len(self.sources_table) == len(self.sources) else ''
        self.N_src = len(self.sources)

        # Restore the PSF model; its own embedded config snapshot supersedes self.model_config
        # so that InitSimulation()'s mutations (sources coords, NumberSources, ...) come back too
        if state.get('PSF_model') is not None:
            self.PSF_model = PSFModelNFM.load(state['PSF_model'], device=device, config=self.model_config)
            if state['PSF_model'].get('config') is not None:
                self.model_config = self._tree_to(state['PSF_model']['config'], device)
        else:
            self.PSF_model = None
        self.model_config['sensor_science']['FieldOfView'] = self.PSF_size

        # mask_full is a full-cube-sized QC mask; it's not stored, just recomputed the same way
        # ExtractSources() does, now that cube_full and the restored sources are both available.
        try:
            self._compute_mask_full()
        except Exception as e:
            self.mask_full = None
            warnings.warn(f"Could not recompute mask_full after loading OB state: {e}")

        # The calibrator bundle, loaded when needed
        self.calibrator, self._calibrator_path = None, None
        if state.get('calibrator_path') is not None:
            self._calibrator_path = self._find_calibrator({'path': state['calibrator_path']})

        # Which sources the model was built for, whether it was fitted and whether the spectra are disentangled with it
        self._model_sources = state.get('model_sources')
        if self._model_sources is None and self.PSF_model is not None: # older states: the model was built for the saved sources
            self._model_sources = self._source_geometry(self.sources.table)
        self.fit_history = state.get('fit_history')
        if self.fit_history is None: # older states do not say whether the model was fitted
            self.fit_history = [{'fit': ['unknown (older state)'], 'repeat': None, 'max_iter': None, 'time': None}] if self.PSF_model is not None else []
        self.PSF_prediction = None
        # Provenance of the full spectra; older states were all disentangled with every slice simulated. The λ_stride setting itself
        # is not part of these states: it stays the one of this OB
        self._λ_stride_spectra = state.get('λ_stride_spectra', 1 if self.sources.spectra_full_true is not None else None)
        self.NGS_jitter = state.get('NGS_jitter', 0.0) # the PSF model of the state already includes it
        self.simulated_sparse, self.simulated_full = None, None

        self.stamp_fraction_ctrl = self._tree_to(state.get('stamp_fraction_ctrl'), device)
        if self.stamp_fraction_ctrl is None and self.PSF_model is not None:
            self.stamp_fraction_ctrl = self._flux_normalization_terms()['stamp_fraction'] # F_norm_λ is kept as the state was fitted with

        # These states have no background: the spectra are kept, marked as to be disentangled again (SimulateField solves both)
        was_disentangled = state.get('disentangled', {'sparse': state.get('is_disentangled', False), 'full': state.get('is_disentangled', False)})
        self.is_disentangled = False
        if any(was_disentangled.values()):
            warnings.warn("This state was saved before the backgrounds were stored: its spectra are restored, but run SimulateField() again "
                          "to disentangle them with the background" + (" (and as total fluxes: they were the fluxes inside the PSF stamp)"
                          if state.get('format_version', 0) < 5 else "") + ". SaveState() then saves the state in the current format.")
        return self


    def _last_fit_loss_weights(self) -> str:
        ''' The weighting of the last FitPSFModel when not the default, as 'positive=0.5,MSE=2700,AO_weight=4,lambda_weights=1/1/1/1/1/1/0';
            empty for the defaults or without a fit '''
        if not self.fit_history:
            return ''
        entry = self.fit_history[-1]
        parts = [f'{term}={weight:g}' for term, weight in (entry.get('loss_weights') or {}).items()]
        if entry.get('AO_weight', 1.0) != 1.0:
            parts.append(f"AO_weight={entry['AO_weight']:g}")
        if entry.get('λ_weights') is not None:
            parts.append('lambda_weights=' + '/'.join(f'{w:g}' for w in entry['λ_weights'])) # ASCII: it goes into FITS headers
        return ','.join(parts)


    def _provenance_header(self) -> fits.Header:
        """ Primary header of the exported products: where they come from and the state of the model. """
        header = fits.Header()
        header['ORIGIN']   = ('TipTorch', 'PSF model of a MUSE NFM observation')
        header['TTVERS']   = (self._tiptorch_version(), 'TipTorch version')
        header['DATE']     = (datetime.now().isoformat(timespec='seconds'), 'file creation')
        if self.primary_header is not None:
            for key in ('OBJECT', 'DATE-OBS', 'EXPTIME', 'RA', 'DEC'):
                if key in self.primary_header:
                    header[key] = self.primary_header[key]
        header['CUBEFILE'] = Path(self.cube_path).name if self.cube_path is not None else '' # reduced cube
        header['RAWFILE']  = Path(self.raw_path).name  if self.raw_path  is not None else '' # raw exposure (telemetry)
        header['PSFMODEL'] = (self.model_type, 'PSF model type')
        header['CALIB']    = self._calibrator_path.name if self._calibrator_path is not None else '' # calibrator bundle
        fitted = sorted({part for entry in self.fit_history for part in entry['fit']})
        header['FITTED']   = (','.join(fitted) if fitted else 'none', 'none: calibrator prediction')
        loss_weights = self._last_fit_loss_weights()
        if loss_weights:
            comment = 'last-fit loss weights'
            # one card holds 65 characters of value + comment; a longer value keeps no comment, instead of a truncation warning
            header['FITLOSS'] = (loss_weights, comment) if len(loss_weights) + len(comment) <= 65 else loss_weights
        if self.NGS_mag is not None:
            header['NGSMAG'] = (round(self.NGS_mag, 2), 'NGS J magnitude from the IRLOS flux')
        header['NGSJIT'] = (round(float(self.NGS_jitter), 2), '[mas] faint-NGS jitter added to the prediction')
        header['NSOURCES'] = (self.N_src, 'number of sources')
        return header


    def _catalog_hdu(self) -> fits.BinTableHDU:
        """ The sources as a FITS table: ID, name, position (0-based cube pixels), sky coordinates if the cube has a WCS, peak, weight. """
        table = self.sources_table
        columns = [
            fits.Column(name='ID',     format='K', array=table.index.to_numpy(dtype=np.int64)),
            fits.Column(name='NAME',   format=f"{max(1, table['name'].str.len().max())}A", array=table['name'].to_numpy()),
            fits.Column(name='X',      format='D', unit='pix', array=table['x_peak'].to_numpy(dtype=float)),
            fits.Column(name='Y',      format='D', unit='pix', array=table['y_peak'].to_numpy(dtype=float)),
        ]
        wcs = self._celestial_wcs()
        if wcs is not None:
            ra, dec = wcs.wcs_pix2world(table['x_peak'].to_numpy(dtype=float), table['y_peak'].to_numpy(dtype=float), 0)
            columns += [fits.Column(name='RA', format='D', unit='deg', array=ra), fits.Column(name='DEC', format='D', unit='deg', array=dec)]
        columns += [
            fits.Column(name='PEAK',   format='D', array=table['peak_value'].to_numpy(dtype=float)),
            fits.Column(name='WEIGHT', format='D', array=table['weight'].to_numpy(dtype=float)),
        ]
        hdu = fits.BinTableHDU.from_columns(columns, name='SOURCES')
        hdu.header['COMMENT'] = 'X, Y: 0-based pixels of the science cube. WEIGHT: weight in the PSF fit, 0 = not fitted.'
        return hdu


    def _noise_level(self) -> Optional[float]:
        """ The noise of the quiet slices of the cube: the 5th percentile over the slices of the median sqrt(STAT) of the valid field,
            empty slices (the Na gap) left out. Sets the quantization step of the compressed flux cubes (see EXPORT_FLUX_STEP). None
            without STAT. """
        if '_noise_level_value' not in self.__dict__:
            level = None
            if self.cube_stat is not None:
                valid = self.valid_mask.squeeze().bool().cpu()
                σ = torch.cat([torch.sqrt(self.cube_stat[i:i + 256][:, valid].clamp(min=0)).median(dim=1).values # by blocks of slices:
                               for i in range(0, self.cube_stat.shape[0], 256)]).numpy()                         # [N_λ, N_valid] is 1.5 GB
                σ = σ[np.isfinite(σ) & (σ > 0)]
                level = float(np.percentile(σ, 5)) if len(σ) else None
            self.__dict__['_noise_level_value'] = level
        return self.__dict__['_noise_level_value']


    def _image_hdu(self, data, header: Optional[fits.Header] = None, name: Optional[str] = None, compression: Optional[str] = None):
        """
        An image extension of Export. compression: None writes it as is; 'flux' quantizes with a fixed step, EXPORT_FLUX_STEP of the noise
        level of the cube (recorded as QSTEP); 'noise' to 1/EXPORT_QUANTIZE_LEVEL of the noise estimated per slice (QLEVEL). Arrays of
        less than 2 dimensions are not compressed.
        """
        data   = np.ascontiguousarray(data, dtype=np.float32)
        header = fits.Header() if header is None else header.copy()
        if compression is None or data.ndim < 2:
            return fits.ImageHDU(data, header=header, name=name)

        noise = self._noise_level() if compression == 'flux' else None
        if noise:
            level = -EXPORT_FLUX_STEP * noise # negative: an absolute step
            header['QSTEP'] = (-level, '[BUNIT] quantization step: errors <= QSTEP/2')
        else:
            level = EXPORT_QUANTIZE_LEVEL
            header['QLEVEL'] = (level, 'quantized to 1/QLEVEL of the noise per slice')
        return fits.CompImageHDU(data, header=header, name=name, compression_type='RICE_1', quantize_level=level,
                                 quantize_method=2, dither_seed=1, tile_shape=(1,) * (data.ndim - 2) + data.shape[-2:])


    def _residual(self, full: bool) -> torch.Tensor:
        """ The data minus the sources and the background, [N_λ, H, W] on CPU: NaN outside the valid field and, in the full cube, at the
            bad voxels (see _bad_voxel_indices). """
        model    = self._simulated(full).detach().cpu()
        data     = self.cube_full if full else self.cube_sparse.cpu()
        residual = data - model
        del model
        for λ0 in range(0, len(residual), 256): # in parts: a background map of the full spectrum is as large as the cube
            λs = slice(λ0, min(λ0 + 256, len(residual)))
            residual[λs] -= self.GetBackground('full' if full else 'sparse', λs).cpu()
        residual[:, ~self.valid_mask.squeeze().bool().cpu()] = float('nan')
        if full:
            bad = self._bad_voxel_indices()
            residual[bad[:, 0], bad[:, 1], bad[:, 2]] = float('nan')
        return residual


    def Export(
        self,
        folder,
        *,
        psfs: bool     = True,
        spectra: bool  = True,
        sources: bool  = True,
        residual: bool = True,
        model: bool    = False,
        spectral: str  = 'full',
        normalize: str = 'sum',
        compress: bool = True,
        prefix: str | None = None,
        overwrite: bool = True,
        λ_batch_size   = None,
        λ_stride       = None,
    ) -> dict:
        """
        Writes the products of the observation to FITS files in 'folder' and returns their paths:

        - <prefix>_spectra.fits: SOURCES, the catalog (ID, name, pixel and sky coordinates, weight), and SPECTRA, a table with the
          wavelength [nm] and one flux column FLUX_<ID> per source (see GetSpectra).
        - <prefix>_psfs.fits: one extension PSF_<ID> per source, its PSF cube [N_λ, N_pix, N_pix] normalized as 'normalize' (see GetPSFs).
        - <prefix>_sources.fits: one extension SRC_<ID> per source, the source as the model puts it in the field: its PSF times its
          spectrum, [N_λ, N_pix, N_pix] in the flux unit of the cube (GetPSFs(normalize='flux')).
        - <prefix>_residual.fits: RESIDUAL [N_λ, H, W], the data minus the sources and the background (NaN outside the valid field and at
          the bad voxels of the cube), and BACKGROUND [N_λ], the background per slice: data = sum of the SRC_<ID> + BACKGROUND + RESIDUAL.
          With a background map (SimulateField(background='map')) BACKGROUND is its level and BKGNODES [N_λ, my, mx] the nodes of its
          structure, to add to it (see the header of the extension and GetBackground()).
        - <prefix>_model.fits (model=True): the simulated field without background, MODEL [N_λ, H, W] (the sum of the SRC_<ID>), and
          BACKGROUND.

        The PSF and source cubes are stamps of the cube, at the place of their source: data[:, j, i] lies at the pixel (STAMPX0 + i,
        STAMPY0 + j) of the cube (0-based, in their header), and their WCS is the one of the cube shifted to the stamp. A source goes back
        into the field with field[:, y0:y0 + n, x0:x0 + n] += SRC (x0, y0 = STAMPX0, STAMPY0; cut at the edges of the cube); DS9 shows
        the pixels of the cube as physical coordinates (LTV1, LTV2). With spectral='sparse', the wavelengths are in a WAVE extension.

        compress: the cubes are written with FITS tile compression, which the FITS readers based on CFITSIO (astropy, DS9, QFitsView, ...)
        decompress by themselves. The source cubes and the model field are quantized with a fixed step, QSTEP in their header: 1 % of the
        noise of the quiet slices of the cube, so the errors (at most QSTEP/2) stay ~100 times under the noise. The residual is quantized
        to 1/16 of its noise per slice (rms error 4 % of the noise), the PSFs to 1/16 of their finest structure (~1e-7 of their peak).
        See EXPORT_FLUX_STEP.
        On J0957 (325 x 314 px), a source cube takes 5-8 MB instead of 60 MB, a PSF cube 21 MB, the residual 300 MB instead of 1.5 GB.
        False writes them uncompressed.

        prefix defaults to the name of the reduced cube. Run SimulateField() with the same 'spectral' first, so that the spectra are
        disentangled: otherwise the approximate PSF-core estimates are written, with a warning (the residual and the model field simulate
        and disentangle them first).

        λ_stride: how the full-spectrum PSFs are rendered (see the λ_stride property; None = self.λ_stride). The headers record it as
        LSTRIDE: in the PSF and source extensions for the PSFs, in SPECTRA for the PSFs the spectra were disentangled with.
        """
        full   = self._is_full(spectral)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        prefix = prefix if prefix is not None else (Path(self.cube_path).stem if self.cube_path is not None else 'MUSE_NFM')
        (self._ensure_model if (psfs or sources or residual or model) else self._ensure_sources)()
        if residual or model:
            self._simulated(full) # first: if the field has to be simulated, it disentangles the spectra that the other files hold

        λ_batch_size = self.λ_batch_size if λ_batch_size is None else λ_batch_size
        λ_stride     = self._resolve_λ_stride(λ_stride)
        primary      = self._provenance_header()
        regime       = 'full' if full else 'sparse'
        compression  = lambda kind: kind if compress else None
        # The sparse wavelengths are not evenly spaced: they are given in a table rather than by the WCS
        wave = lambda: [] if full else [fits.BinTableHDU.from_columns(
            [fits.Column(name='WAVE', format='D', unit='nm', array=np.asarray(self.λ_sparse, dtype=float).ravel())], name='WAVE')]
        written = {}

        if spectra:
            table = self.GetSpectra(spectral=spectral)
            columns = [fits.Column(name='WAVE', format='D', unit='nm', array=table.index.to_numpy(dtype=float))]
            columns += [fits.Column(name=f'FLUX_{ID}', format='E', unit=self.flux_unit, array=table[ID].to_numpy(dtype=np.float32)) for ID in table.columns]
            spectra_hdu = fits.BinTableHDU.from_columns(columns, name='SPECTRA')
            spectra_hdu.header['DISENT']   = (bool(table.attrs['disentangled']), 'disentangled with the current model')
            spectra_hdu.header['SPECTRAL'] = (regime, 'wavelength sampling')
            if full and self.sources.spectra_full_true is not None and self._λ_stride_spectra is not None:
                spectra_hdu.header['LSTRIDE'] = (int(self._λ_stride_spectra), 'disentangled with PSFs of this LSTRIDE')

            path = folder / f'{prefix}_spectra.fits'
            fits.HDUList([fits.PrimaryHDU(header=primary), self._catalog_hdu(), spectra_hdu]).writeto(path, overwrite=overwrite)
            written['spectra'] = path

        # The PSF and source cubes, from one simulation of the PSFs: {kind: (path, normalization, extension prefix)}
        stamps = {}
        if psfs:
            stamps['psfs'] = (folder / f'{prefix}_psfs.fits', normalize, 'PSF')
        if sources:
            stamps['sources'] = (folder / f'{prefix}_sources.fits', 'flux', 'SRC')
        for path, norm, _ in stamps.values():
            header = primary.copy()
            header['PSFNORM'] = (str(norm), 'sum|peak|total: unit per slice; flux: source')
            if norm == 'flux':
                header['BUNIT'] = self.flux_unit
            fits.HDUList([fits.PrimaryHDU(header=header), self._catalog_hdu(), *wave()]).writeto(path, overwrite=overwrite)

        if stamps:
            # Appended a few sources at a time: the full-spectrum PSFs of a crowded field do not fit in memory together
            ids = self.sources_table.index.tolist()
            chunk = 8
            for start in tqdm(range(0, len(ids), chunk), desc='Exporting PSFs', disable=len(ids) <= chunk):
                chunk_ids = ids[start:start + chunk]
                positions = self._positions(chunk_ids)
                PSFs = self._source_PSFs(positions, full, λ_batch_size, False, λ_stride)
                for path, norm, extension in stamps.values():
                    cubes = self._PSF_cubes(chunk_ids, positions, self._normalize_PSFs(PSFs, full, norm, positions), full, norm, λ_stride)
                    with fits.open(path, mode='append') as hdul:
                        for ID, cube in cubes.items():
                            hdul.append(self._image_hdu(cube.data, cube.header, f'{extension}_{ID}', compression('flux' if norm == 'flux' else 'noise')))
                    del cubes
                del PSFs
            written.update({kind: path for kind, (path, _, _) in stamps.items()})

        if residual or model:
            background = [fits.ImageHDU((self.background_full if full else self.background_sparse).detach().cpu().numpy().astype(np.float32), name='BACKGROUND')]
            map_nodes = self._map_nodes('full' if full else 'sparse')
            if map_nodes is not None: # a background map: its level per slice in BACKGROUND, the nodes of its structure here
                nodes_header = fits.Header()
                nodes_header['COMMENT'] = 'Background map: background(l, y, x) = BACKGROUND(l) + sum_ab BKGNODES(l, a, b) gy(a, y) gx(b, x)'
                nodes_header['COMMENT'] = 'gy, gx: linear interpolation between nodes spread evenly over the frame along y and x,'
                nodes_header['COMMENT'] = 'the first and the last node on its edge pixels'
                background.append(fits.ImageHDU(map_nodes.detach().cpu().numpy().astype(np.float32), nodes_header, name='BKGNODES'))
            field_header = self._stamp_header((0, 0), full)
            for key in ('STAMPX0', 'STAMPY0', 'LTV1', 'LTV2', 'PSFNORM'):
                del field_header[key]
            field_header['BUNIT'] = self.flux_unit

        if residual:
            header = field_header.copy()
            header['COMMENT'] = 'data = sum of the sources (SRC_<ID>) + BACKGROUND + RESIDUAL'
            header['COMMENT'] = 'NaN: outside the valid field and at the bad voxels of the cube'
            path = folder / f'{prefix}_residual.fits'
            hdul = fits.HDUList([fits.PrimaryHDU(header=primary), self._image_hdu(self._residual(full).numpy(), header, 'RESIDUAL', compression('noise')),
                                 *background, *wave()])
            hdul.writeto(path, overwrite=overwrite)
            del hdul
            written['residual'] = path

        if model:
            path = folder / f'{prefix}_model.fits'
            hdul = fits.HDUList([fits.PrimaryHDU(header=primary), self._image_hdu(self._simulated(full).detach().cpu().numpy(), field_header, 'MODEL', compression('flux')),
                                 *background, *wave()])
            hdul.writeto(path, overwrite=overwrite)
            del hdul
            written['model'] = path

        if self.verbose:
            for kind, path in written.items():
                print(f"Exported {kind}: {path} ({path.stat().st_size / 1e6:.1f} MB)")
        return written


    def __repr__(self) -> str:
        try:
            return self._summary()
        except Exception as e: # a summary must never fail
            return f"<MUSEObservation {self.cube_path} (summary unavailable: {e})>"


    def _summary(self) -> str:
        """ The state of the OB, printed by repr: the input data, the observing conditions and the simulation. """
        item = lambda key, value, width: f"- {key + ':':<{width}}{value}"

        # ── Input data ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
        H, W = self.cube_full.shape[-2:]
        λ = np.asarray(self.λ_full, dtype=float)
        name = Path(self.cube_path).name if self.cube_path is not None else 'MUSE NFM cube'
        lines = ["Input data info:",
                 item('Cube',     f"{name} ({W} × {H} × {self.N_wvl_full})", 11),
                 item('λ range',  f"{λ.min():.1f}-{λ.max():.1f} nm, {self.N_wvl} sparse bins", 11),
                 item('Raw file', Path(self.raw_path).name if self.raw_path is not None else 'none', 11)]

        # ── Observing conditions: the headers and the telemetry ────────────────────────────────────────────────────────────────────
        params = []
        header = self.primary_header
        if header is not None:
            if str(header.get('OBJECT', '')).strip(): params.append(('Target',   str(header['OBJECT']).strip()))
            if 'DATE-OBS' in header:                  params.append(('Observed', header['DATE-OBS']))
            if 'EXPTIME' in header:                   params.append(('Exposure', f"{float(header['EXPTIME']):.0f} s"))
        telemetry = self.reduced_telemetry if self.raw_path is not None else None
        if isinstance(telemetry, pd.DataFrame) and len(telemetry):
            row   = telemetry.iloc[0]
            value = lambda key: float(row[key]) if key in row and pd.notna(row[key]) else None
            # Ground-layer fraction: GALACSI's estimate from the LGS WFSs, else MASS-DIMM's
            GLF = [value(f'LGS{i}_TUR_GND') for i in range(1, 5)]
            GLF = np.mean([g for g in GLF if g is not None]) if any(g is not None for g in GLF) else value('MASS-DIMM Cn2 fraction at ground')
            if value('NGS mag')         is not None: params.append(('NGS',     f"{value('NGS mag'):.1f} mag"))
            if value('Seeing (header)') is not None: params.append(('Seeing',  f"{value('Seeing (header)'):.2f}\""))
            if value('Airmass')         is not None: params.append(('Airmass', f"{value('Airmass'):.2f}"))
            if value('Tau0 (header)')   is not None: params.append(('τ₀',      f"{value('Tau0 (header)') * 1e3:.1f} ms"))
            if GLF is not None:                      params.append(('GLF',     f"{GLF:.2f}"))
        lines += ["", "OB params:"] + ([item(key, val, 11) for key, val in params] or ["- unknown (no headers or telemetry)"])

        # ── Simulation ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
        lines += ["", "Simulation:"]
        table = self.sources_table
        if table is None or len(table) == 0:
            lines.append(item('Num. sources', 'None', 16))
        else:
            fitted = int((table['weight'] > 1e-6).sum())
            named  = [n for n in table['name'] if n]
            text   = f"{len(table)} ({fitted} fitted, {len(table) - fitted} simulated only"
            if named: # the names when a few, their number in a crowded field
                text += f"; named {', '.join(named)}" if len(named) <= 6 else f"; {len(named)} named"
            text  += ")"
            lines.append(item('Num. sources', text, 16))

        model_name = {'tiptorch': 'TipTorch', 'psfao': 'PSFAO', 'moffat': 'Moffat', 'gaussian': 'Gaussian'}.get(self.model_type, self.model_type)
        if self.PSF_model is None:
            lines.append(item('PSF model', f"{model_name}, not built", 16))
        else:
            if self.fit_history:
                parts = sorted({part for entry in self.fit_history for part in entry['fit']})
                state = f"fitted ({', '.join(parts)}; {len(self.fit_history)} run{'s' if len(self.fit_history) > 1 else ''}"
                loss_weights = self._last_fit_loss_weights()
                state += f"; loss weights {loss_weights})" if loss_weights else ")"
            else:
                state = "initial guess"
            lines.append(item('PSF model', f"{model_name}, {state}", 16))
            if self._calibrator_path is not None:
                lines.append(item('Calibrator', self._calibrator_path.name, 16))
            if self.NGS_jitter > 0:
                lines.append(item('NGS jitter', f"+{self.NGS_jitter:.0f} mas added to the prediction (NGS J = {self.NGS_mag:.1f} from the IRLOS "
                                                f"flux, fainter than the calibrator's training stars)", 16))

        for label, simulated, regime in (('Sparse cube', self.simulated_sparse, 'sparse'), ('Full cube', self.simulated_full, 'full')):
            # A state of format 6 restores the spectra without the field: it is rendered from them when needed (_simulated)
            lines.append(item(label, 'present' if simulated is not None else
                              'restored, rendered from the spectra on first use' if self._disentangled[regime] else 'not simulated', 16))
        stride = self._λ_stride_spectra
        lines.append(item('Full spectra', ('present' + (f" (PSFs: 1 slice in {stride} simulated)" if stride is not None and stride > 1 else ''))
                                          if self._disentangled['full'] else 'not extracted', 16))
        if self.λ_stride > 1:
            lines.append(item('λ_stride', f"{self.λ_stride} (full-spectrum PSFs: 1 slice in {self.λ_stride} simulated, the others interpolated)", 16))
        if self.PSF_model is not None and table is not None and len(table) and \
           not self._same_geometry(self._model_sources, self._source_geometry(table.reset_index())):
            lines.append(item('Note', "the sources changed: the model is rebuilt on next use, keeping the fitted PSF", 16))

        return '\n'.join(lines)


    def cleanup(self):
        """Explicitly clean up GPU memory and delete large objects."""
        # Delete PSF model and its internal tensors
        if self.PSF_model is not None:
            del self.PSF_model
            self.PSF_model = None
        
        # Delete GPU tensors
        gpu_attrs = ['cube_sparse', 'canvas_sparse', 'valid_mask', 'simulated_sparse', 'residue_sparse', 'λ_sparse']
        for attr in gpu_attrs:
            if hasattr(self, attr) and getattr(self, attr) is not None:
                tensor = getattr(self, attr)
                if isinstance(tensor, torch.Tensor) and tensor.device.type == 'cuda':
                    tensor.detach().cpu()  # Move to CPU first to ensure cleanup
                    del tensor
                    setattr(self, attr, None)
        
        # Delete CPU tensors (to free RAM)
        cpu_attrs = ['cube_full', 'cube_stat', 'mask_full', 'simulated_full', 'residue_full', 'λ_full', 'flux_λ_norm']
        for attr in cpu_attrs:
            if hasattr(self, attr) and getattr(self, attr) is not None:
                tensor = getattr(self, attr)
                if isinstance(tensor, torch.Tensor):
                    if tensor.device.type == 'cuda':
                        tensor.detach().cpu()
                del tensor
                setattr(self, attr, None)
        
        self.bad_voxel_table, self._bright_regime = None, None

        # Delete source data tensors
        if hasattr(self, 'sources') and self.sources is not None:
            for attr in ['spectra_sparse', 'spectra_full', 'spectra_res_sparse', 'spectra_res_full', 'imgs_sparse']:
                if hasattr(self.sources, attr):
                    tensor = getattr(self.sources, attr)
                    if tensor is not None:
                        if isinstance(tensor, torch.Tensor) and tensor.device.type == 'cuda':
                            tensor.detach().cpu()
                        del tensor
                        setattr(self.sources, attr, None)
        
        # Delete model config and other large objects
        if hasattr(self, 'model_config') and self.model_config is not None:
            self.model_config = None
        
        if hasattr(self, 'reduced_telemetry') and self.reduced_telemetry is not None:
            self.reduced_telemetry = None
        
        # Force GPU memory cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


    def __del__(self):
        """Destructor called when the object is garbage collected."""
        try:
            self.cleanup()
        except Exception:
            # Silently ignore errors during cleanup to avoid issues during interpreter shutdown
            pass




# %%
import matplotlib.patches as patches


def split_field_into_tiles(image_shape: tuple, N_tiles_x: int, N_tiles_y: int, border_offset: int=0) -> list:
    """
    Split an image into N_tiles_x x N_tiles_y tiles with an optional border offset.

    Args:
        image_shape: Tuple of (height, width) for the image
        N_tiles_x: Number of tiles along x-axis
        N_tiles_y: Number of tiles along y-axis
        border_offset: Pixels to exclude from borders

    Returns:
        List of dictionaries containing tile information with x_range and y_range
    """
    height, width = image_shape[-2:]

    # Calculate effective dimensions after applying border offset
    eff_height = height - 2 * border_offset
    eff_width  = width  - 2 * border_offset

    # Calculate tile sizes
    tile_height = eff_height // N_tiles_y
    tile_width = eff_width // N_tiles_x

    tiles = []

    for i in range(N_tiles_y):
        for j in range(N_tiles_x):
            # Calculate tile boundaries with offset
            y_min = border_offset + i * tile_height
            y_max = border_offset + (i + 1) * tile_height
            x_min = border_offset + j * tile_width
            x_max = border_offset + (j + 1) * tile_width

            # Ensure the last tiles include any remaining pixels
            if i == N_tiles_y - 1:  y_max = height - border_offset
            if j == N_tiles_x - 1:  x_max = width - border_offset

            tile_info = {
                'ROI': (slice(y_min, y_max), slice(x_min, x_max)),
                'ID': (i, j)
            }
            tiles.append(tile_info)

    return tiles


def visualize_field_tiles(
    image,
    tiles: list,
    title: str = 'Field Tiles',
    cmap: str = 'gray',
    norm = None,
    alpha: float = 0.7
) -> None:
    """
    Visualize the tiling of an image.

    Args:
        image: The image data to display
        tiles: List of tile dictionaries as returned by split_field_into_tiles
        title: Plot title
        cmap: Colormap for the image display
        norm: Normalization for the image display
        alpha: Alpha value for the rectangle overlay
    """
    if torch.is_tensor(image):
        if image.dim() > 2:
            # If multi-channel/wavelength, take mean or sum
            display_img = image.mean(dim=0).cpu().numpy()
        else:
            display_img = image.cpu().numpy()
    else:
        if image.ndim > 2:
            # If multi-channel/wavelength, take mean or sum
            display_img = image.mean(axis=0)
        else:
            display_img = image

    plt.figure(figsize=(10, 8))
    plt.imshow(display_img, origin='lower', cmap=cmap, norm=norm)

    colors = plt.cm.tab10.colors

    for i, tile in enumerate(tiles):
        slice_y, slice_x = tile['ROI']
        y_min, y_max = slice_y.start, slice_y.stop
        x_min, x_max = slice_x.start, slice_x.stop
        width = x_max - x_min
        height = y_max - y_min

        color = colors[i % len(colors)]
        rect = patches.Rectangle(
            (x_min, y_min), width, height,
            linewidth=2, edgecolor=color, facecolor='none', alpha=alpha
        )
        plt.gca().add_patch(rect)

        # Add tile ID label
        plt.text(
            x_min + width/2, y_min + height/2,
            f"Tile {tile['ID']}", color=color,
            ha='center', va='center', fontweight='bold'
        )

    plt.title(title)
    plt.tight_layout()
    plt.show()

# %%
