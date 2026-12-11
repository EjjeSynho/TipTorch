import torch
import numpy as np
from tiptorch.tools.cubic_splines import natural_cubic_spline_coeffs, NaturalCubicSpline

from tiptorch.PSF_models.TipTorch import TipTorch
from tiptorch.tools.static_phase import ArbitraryBasis, PixelmapBasis, ZernikeBasis, MUSEPhaseBump
from tiptorch.tools.utils import PupilVLT
from tiptorch.managers.config_manager import MultipleTargetsInDifferentObservations
from tiptorch.managers.input_manager  import InputsManager, InputsManagersUnion
from tiptorch.tools.normalizers import DataTransform, Uniform, Uniform0_1, SoftmaxInv, Identity, SafeLog10

from warnings import warn
from tiptorch._config import default_device
import functools
import gc


class PSFModelNFM:
    # Valid PSD regime identifiers
    _VALID_REGIMES = ('physics-based', 'psfao', 'hybrid')

    def __init__(
        self,
        config,
        multiple_obs   = False,
        LO_NCPAs       = True,
        chrom_defocus  = False,
        use_Moffat     = False,   # Deprecated: use model_type='hybrid' instead
        retain_PSDs    = False,
        Z_mode_max     = 9,
        N_spline_nodes = 5,
        device         = default_device,
        dtype          = torch.float32,
        model_type     = None,    # 'physics-based' | 'psfao' | 'hybrid'
        anisotropic_jitter = False, # stretch the isotropic jitter J by J_aniso along the axis at the angle J_angle (image frame)
        wing_kernel        = False, # image-frame wing of the PSF (TipTorch.WingKernel): wing_frac (chromatic), wing_width, wing_width_t, wing_angle
        resampling         = 'exact', # TipTorch.OTF2PSF: 'exact' detector sampling, or 'legacy' (crop + bilinear resize, to reproduce older fits)
        *, # MUSE NFM spectral data
        λ_min        = 475.e-9,
        λ_max        = 935.e-9,
        num_λ_slices = 3681,
    ):
        # Resolve model_type: explicit argument wins; fall back to use_Moffat for backward compat
        if model_type is None:
            model_type = 'hybrid' if use_Moffat else 'physics-based'
            
        if model_type not in self._VALID_REGIMES:
            raise ValueError(f"model_type must be one of {self._VALID_REGIMES}, got '{model_type}'")

        self.Z_mode_max    = Z_mode_max
        self.LO_N_params   = None
        self.retain_PSDs   = retain_PSDs
        self.LO_NCPAs      = LO_NCPAs
        self.model_type    = model_type
        self.use_Moffat    = model_type in ('hybrid',)   # kept for backward compat
        self.chrom_defocus = chrom_defocus and LO_NCPAs
        # Jitter kernel = the isotropic TT jitter J [mas] (chromatic through the J_ctrl splines, achromatic with chrom_defocus) stretched by the
        # dimensionless coefficient J_aniso along the axis at the angle J_angle [deg] in the IMAGE frame: TipTorch.JitterKernel takes the sigmas
        # along its own first (Jx) and second (Jy) axes rotated by Jxy, so Jx = J, Jy = J * J_aniso, Jxy = J_angle -- J_aniso = 1 is exactly the
        # isotropic kernel at any angle, J_aniso = 1.1 widens the jitter sigma by 10 % along the axis. The stretch axis is the second image axis
        # (the image columns, V) at J_angle = 0, the axis of the wing at wing_angle = 0 and of the detector-frame elongation of the NFM data.
        # The stretch and its angle are ACHROMATIC: the residual tip/tilt jitter is physically isotropic, what J_aniso absorbs is an
        # instrument-frame ellipticity of the PSF (e.g. the one left by the MUSE NFM post-processing). J_aniso >= 1 is the convention (a squeeze
        # is the same kernel as a stretch along the perpendicular axis, with the elongation left in J); STD_fitter.py folds a fitted squeeze into it.
        # TipTorch builds the kernel on the image-frame frequency grid, so it does not turn with the pupil angle (J_angle = 0 stays along the
        # image axes whatever the derotator state).
        self.anisotropic_jitter = anisotropic_jitter
        # Elongated "wing" of the PSF along the image columns (rotated by wing_angle), fixed in the image frame: the detector-frame
        # halo excess of the MUSE NFM data (slicer or spectrograph spread?) that neither the pupil-frame PSDs nor a jitter can represent.
        # Inputs: wing_frac (flux fraction, chromatic, fitted) and the achromatic shape wing_width [px] along the axis, wing_width_t [px]
        # across it (0 = a one-dimensional line) and wing_angle [deg], created non-optimizable: dataset-wide constants (5 x 1.5 px, 0 deg)
        self.wing_kernel   = wing_kernel
        self.resampling    = resampling
        self.__config_raw  = config # Input config dictionary, defined in TipTop-style
        self.device        = torch.device(device)
        self.dtype         = dtype

        self.use_splines = bool(N_spline_nodes) # the chromatic parameters are represented by a few control λs, or sampled on the simulated grid
        if self.use_splines:
            if N_spline_nodes < 2 or N_spline_nodes > num_λ_slices:
                raise ValueError(f"Number of control wavelengths for spline representation must be between 2 and {num_λ_slices}. Got {N_spline_nodes}.")
                
        # The PSF model can be used in two configurations:
        #  1) Simulating different sources in multiple observations with different conditions -- used mostly in ML training and PSF model calibration
        #  2) Simulating multiple sources in the same observation -- the practical use-case when multiple sources are simulated in one science exposure.
        #                                                            In this case, atmospheric conditions and AO correction is shared by all sources
        self.multiple_obs = multiple_obs
        
        _config = self._init_configs(self.__config_raw) # Processed and converted config
        self.λ_sim = _config['sources_science']['Wavelength'].squeeze()

        # Full spectrum span of MUSE NFM
        self.λ_min = λ_min
        self.λ_max = λ_max
        self.Δλ    = (self.λ_max - self.λ_min) / (num_λ_slices - 1)
        self.num_λ_slices = num_λ_slices
        self.λ_full = torch.linspace(self.λ_min, self.λ_max, self.num_λ_slices, device=self.device, dtype=self.λ_sim.dtype)
        
        # Initialize the TipTorch model
        self._init_model(_config)
        self.model.use_wing = self.wing_kernel
        # Initialize LO NCPAs
        if LO_NCPAs:
            self._init_NCPAs()
        
        # Chromatic blur: either the chromatic defocus (the jitter is then achromatic) or the chromatic jitter J itself. The jitter width is always
        # the isotropic J; the anisotropy, when enabled, is the achromatic stretch composed with it in _resolve_jitter (see anisotropic_jitter)
        self.jitter_params = ['J']
        # The achromatic entries of the stretched kernel, fitted jointly with the jitter width; empty when the kernel stays isotropic
        self.aniso_jitter_params  = ['J_aniso', 'J_angle'] if self.anisotropic_jitter else []
        self.polychromatic_params = ['F', 'dx', 'dy', 'bg', 'F_norm_λ'] + (['chrom_defocus'] if self.chrom_defocus else self.jitter_params) + \
                                    (['wing_frac'] if self.wing_kernel else [])

        if self.use_splines:
            # If splines are used, the chromatic parameters are represented by their values at a few control wavelengths and interpolated at the simulated
            # wavelengths using natural cubic splines. If so, all parameters must be defined only at the control wavelengths. Unlike objects spectra,
            # the chromatic behavior of the PSF is generally smooth and doesn't have high-frequency features, so a small number of control λs is fine.
            # The same control wavelengths must be used for all chromatic parameters to ensure consistency.
            self.N_wvl_ctrl    = N_spline_nodes
            self.norm_wvl      = Uniform0_1(a=self.λ_min, b=self.λ_max) # [nm], MUSE NFM wavelength range
            self.λ_ctrl_norm   = torch.linspace(0, 1, self.N_wvl_ctrl, device=self.device) # control λ nodes normalized to [0...1]
            self.λ_ctrl        = self.norm_wvl.inverse(self.λ_ctrl_norm) # [nm], control λs re-normalized back to the physical range
            self.λ_sim_normed  = self.norm_wvl(self.λ_sim) # [0...1], simulated wavelengths normalized to [0...1] range for spline evaluation
            self.λ_full_normed = self.norm_wvl(self.λ_full) # normalized full spectrum wavelengths for spline evaluation (if splines are used)

        self._init_model_inputs()
        
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            
        if self.device.type == 'mps':
            torch.mps.empty_cache()
    
    
    @staticmethod
    def _tree_to_cpu(obj):
        """Recursively detach tensors and move them to CPU for portable serialization."""
        if torch.is_tensor(obj):
            return obj.detach().cpu().clone()
        
        if isinstance(obj, dict):
            return {k: PSFModelNFM._tree_to_cpu(v) for k, v in obj.items()}
        
        if isinstance(obj, (list, tuple)):
            return type(obj)(PSFModelNFM._tree_to_cpu(v) for v in obj)
        
        return obj


    def save(self, *, cpu: bool = True):
        """
        Serialize the wrapper state.

        The returned object is intentionally a plain Python dictionary suitable for
        torch.save(...).  It stores both:
          1. constructor arguments needed to rebuild the wrapper; and
          2. mutable state that may have changed after construction.
        """
        dtype_name = str(self.model.dtype).replace('torch.', '') if hasattr(self.model, 'dtype') else str(self.dtype).replace('torch.', '')

        store_data = {
            # Constructor state.
            'config':         self.__config_raw,
            'multiple_obs':   self.multiple_obs,
            'LO_NCPAs':       self.LO_NCPAs,
            'chrom_defocus':  self.chrom_defocus,
            'anisotropic_jitter': self.anisotropic_jitter,
            'wing_kernel':    self.wing_kernel,
            'resampling':     self.resampling,
            'model_type':     self.model_type,
            'use_Moffat':     self.use_Moffat,   # kept for backward compat readers
            'retain_PSDs':    self.retain_PSDs,
            'Z_mode_max':     self.Z_mode_max,
            'N_spline_nodes': self.N_wvl_ctrl if self.use_splines else None,

            # Full MUSE-NFM spectral grid definition.
            'λ_min':         self.λ_min,
            'λ_max':         self.λ_max,
            'num_λ_slices':  self.num_λ_slices,

            # Mutable runtime state.
            'inputs': self.inputs_manager.save(),
            
            'device':         str(self.device),
            'dtype':          dtype_name,
        }

        return self._tree_to_cpu(store_data) if cpu else store_data


    @classmethod
    def load(cls, store_data: dict, *, device=None, config=None):
        """
        Reconstruct a PSFModelNFM instance from save() output.

        Parameters
        ----------
        store_data : dict
            Dictionary produced by PSFModelNFM.save().
        device : str | torch.device | None
            Optional device override.  If None, uses the device stored in the save.
        config : dict | None
            Fallback config to use when the store was created before config
            serialization was added (backward compatibility).
        """
        
        def _dtype_from_name(dtype):
            """Accept torch.dtype objects and names such as 'float32' / 'torch.float32'."""
            if isinstance(dtype, torch.dtype):
                return dtype
            if dtype is None:
                return torch.float32
            name = str(dtype).replace('torch.', '')
            return getattr(torch, name)
        
        
        def _restore_manager(manager, payload, device):
            out = manager.load(payload)
            out.to_float()
            out.to(device)
            return out
        
        def _restore_config(config, device):
            # Raw configs (a list of per-observation configs, or a single one without 'NumberSources') are merged and converted by
            # _init_configs itself; only a pre-processed config (tensors) is moved to the requested device here
            if isinstance(config, (list, tuple)) or 'NumberSources' not in config:
                return config
            
            sample_value = config['atmosphere']['Seeing']
            if not (torch.is_tensor(sample_value) and sample_value.device == device):
                from tiptorch.managers.config_manager import ConfigManager
                config_manager = ConfigManager()
                config_manager.Convert(config, framework='pytorch', device=device)
                
            return config
        
        λ_min, λ_max, num_λ_slices = store_data['λ_min'], store_data['λ_max'], store_data['num_λ_slices']

        device = torch.device(device if device is not None else store_data.get('device', default_device))
        dtype  = _dtype_from_name(store_data.get('dtype', torch.float32))

        _raw_config = store_data.get('config', config)
        if _raw_config is None:
            raise ValueError("The saved file does not contain a 'config' entry (old format). Pass the config explicitly via PSFModelNFM.load(..., config=ob.model_config).")

        new_instance = cls(
            config         = _restore_config(_raw_config, device),
            multiple_obs   = store_data.get('multiple_obs', store_data.get('multiple_OBs', False)),
            LO_NCPAs       = store_data.get('LO_NCPAs', True),
            chrom_defocus  = store_data.get('chrom_defocus', False),
            anisotropic_jitter = store_data.get('anisotropic_jitter', False),
            wing_kernel    = store_data.get('wing_kernel', False),
            resampling     = store_data.get('resampling', 'exact'),
            model_type     = store_data.get('model_type', 'hybrid' if store_data.get('use_Moffat', False) else 'physics-based'),
            retain_PSDs    = store_data.get('retain_PSDs', False),
            Z_mode_max     = store_data.get('Z_mode_max', 9),
            N_spline_nodes = store_data.get('N_spline_nodes', None),
            device         = device,
            dtype          = dtype,
            λ_min          = λ_min,
            λ_max          = λ_max,
            num_λ_slices   = num_λ_slices,
        )

        # Restore inputs and backup inputs.
        new_instance.inputs_manager = _restore_manager(new_instance.inputs_manager, store_data.get('inputs'), device)

        return new_instance


    def cleanup(self):
        """Explicitly clean up GPU memory"""       
        # Clean up model (which will trigger TipTorch cleanup)
        del self.inputs_manager, self.λ_sim
        
        if self.LO_NCPAs:
            del self.LO_basis
            
        if self.use_splines:
            del self.λ_ctrl_norm,  self.λ_ctrl, self.norm_wvl, self.λ_sim_normed, self.λ_full_normed

        self.model.cleanup()
        gc.collect()
        
        # Clear cache
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
        if self.device.type == 'mps':
            torch.mps.empty_cache()
            torch.mps.synchronize()
            
    
    def __del__(self):
        """Class destructor to ensure the GPU memory is freed"""
        try:
            self.cleanup()
        except Exception:
            pass # Avoid errors during interpreter shutdown
    
 
    def copy(self):
        """
        Create a deep copy of the PSFModelNFM instance, including the internal TipTorch model.
        
        Returns:
        --------
        PSFModelNFM
            A new instance with copied parameters and model state
        """
        import copy
        
        # Create a new instance with the same configuration
        new_instance = PSFModelNFM(
            config          = copy.deepcopy(self.__config_raw),
            multiple_obs    = self.multiple_obs,
            LO_NCPAs        = self.LO_NCPAs,
            chrom_defocus   = self.chrom_defocus,
            anisotropic_jitter = self.anisotropic_jitter,
            wing_kernel     = self.wing_kernel,
            resampling      = self.resampling,
            N_spline_nodes  = self.N_wvl_ctrl if self.use_splines else None,
            model_type      = self.model_type,
            Z_mode_max      = self.Z_mode_max,
            device          = self.device,
            dtype           = self.model.dtype,
            λ_min           = self.λ_min,
            λ_max           = self.λ_max,
            num_λ_slices    = self.num_λ_slices,
        )
        # Deep copy the TipTorch model state
        if hasattr(self.model, 'state_dict'):
            new_instance.model.load_state_dict(copy.deepcopy(self.model.state_dict()))
        
        new_instance.model.is_float   = self.model.is_float
        new_instance.model.dtype      = self.model.dtype
        new_instance.model.tomography = self.model.tomography
        new_instance.model.approx_noise_gain = self.model.approx_noise_gain
        
        # Copy wavelengths (handled by config as well)
        new_instance.λ_sim = self.λ_sim.clone()
        
        # Deep copy the inputs manager using its built-in copy method
        if hasattr(self, 'inputs_manager'):
            new_instance.inputs_manager = self.inputs_manager.copy()

        # Deep copy the backup manager
        if hasattr(self, 'backup_manager'):
            new_instance.backup_manager = self.backup_manager.copy()
        
        # Copy spline control points if using splines
        if self.use_splines and hasattr(self, 'λ_ctrl'):
            new_instance.λ_ctrl_norm = self.λ_ctrl_norm.clone()
            if hasattr(self, 'norm_wvl'):
                new_instance.norm_wvl = copy.deepcopy(self.norm_wvl)
        
        # Copy LO basis for NCPAs (if it exists)
        if hasattr(self, 'LO_basis'):
            # The basis is already recreated in __init__, but we need to ensure
            # it has the same state if there are any learned parameters
            if hasattr(self.LO_basis, 'basis'):
                new_instance.LO_basis.basis = self.LO_basis.basis.clone()
            
            if hasattr(self.LO_basis, 'OPD_map'):
                raise NotImplementedError("LO basis with PixelmapBasis is not supported yet.")
                # new_instance.LO_basis.OPD_map = self.LO_basis.OPD_map.clone()
        
        return new_instance


    def _init_configs(self, config):
        if type(config) is dict and 'NumberSources' in config:
            return config # Already pre-processed config, no need to merge or convert
        
        if len(config) > 1: # Multiple sources
            if self.multiple_obs:
                model_config = MultipleTargetsInDifferentObservations(config, device=self.device)
            else:
                raise NotImplementedError("Multiple sources in one observation case is not implemented yet.")
        else:
            model_config = MultipleTargetsInDifferentObservations(config, device=self.device)

        return model_config


    @staticmethod
    @functools.lru_cache(maxsize=2048)
    def _VLT_pupil(angle_deg: float) -> torch.Tensor:
        ''' Analytic UT4 pupil [320, 320] rotated counter-clockwise by angle_deg, cached per angle (the calibrator revisits the same observations) '''
        return torch.tensor(PupilVLT(samples=320, rotation_angle=angle_deg), dtype=torch.float32)


    def _init_model(self, config):
        # The pupil is generated analytically for every pupil angle of the config: TipTorch calls the generator per observation
        # (PupilAngle may hold one angle per observation, see the TipTorch class docstring for the rotation sense)
        pupil = lambda angle: self._VLT_pupil(round(float(angle), 4))

        physics_on = self.model_type != 'psfao'
        PSD_include = {
            'fitting':         True,
            'WFS noise':       physics_on,
            'spatio-temporal': physics_on,
            'aliasing':        False,
            'chromatism':      physics_on,
            'diff. refract':   physics_on,
            'Moffat':          self.model_type in ('hybrid', 'psfao'),
        }
        
        self.model = TipTorch(
            AO_config = config,
            AO_type = 'LTAO' if self.model_type in ('physics-based', 'hybrid') else 'PSFAO',
            pupil = pupil,
            PSD_include = PSD_include,
            norm_regime = 'sum',
            device = self.device,
            oversampling = 1,
            retain_PSDs = self.retain_PSDs,
            dtype = self.dtype,
            resampling = self.resampling,
            # One grid for the whole spectrum: the sparse wavelengths, the batches of the full spectrum and any wavelength subset give the
            # same PSF at the same wavelength (see TipTorch.InitGrids)
            grid_wavelengths = (self.λ_min, self.λ_max),
        )


    def _init_NCPAs(self): 
        # LO_basis = PixelmapBasis(model, ignore_pupil=False)
        Z_basis = ZernikeBasis(self.model, N_modes=self.Z_mode_max, ignore_pupil=False)
        sausage_basis = MUSEPhaseBump(self.model, ignore_pupil=False)

        # LO NCPAs + phase bump are optimized jointly
        composite_basis = torch.concat([
            (sausage_basis.OPD_map).unsqueeze(0).flip(-2)*5e6*self.model.pupil.unsqueeze(0),
            Z_basis.basis[2:self.Z_mode_max,...]
        ], dim=0)
        # We need a composite basis because of the presence of phase bump mode, which is not orthogonal to the Zernike modes
        self.LO_basis = ArbitraryBasis(self.model, composite_basis, ignore_pupil=False)
        self.LO_N_params = self.LO_basis.N_modes
        
    
    def update_manager_params(self, x_dict: dict, src_ids: bool | None = None) -> None:
        if self.multiple_obs:
            if src_ids is not None:
                raise warn("Source selection is not implemented yet for multiple observations case. All sources will be updated.")
            
            self.inputs_manager.update(x_dict)
        else:
            # Update only the values related to the simulated sources if src_ids is specified
            self.inputs_manager.input_managers['per_src'].update(x_dict, selected_ids=src_ids)
            # Shared parameters are updated for all sources regardless of src_ids selection
            self.inputs_manager.input_managers['shared'].update(x_dict)
    
    
    def _init_model_inputs(self):
        if self.multiple_obs:
            # This configuration assumes that no inputs are shared between different sources
            self.inputs_manager = InputsManager()
            
            def add_input(name: str, values: torch.Tensor, norm: DataTransform=Identity(), optimizable: bool=True, is_shared: bool=False):
                # is_shared flag is ignored in this configuration since all inputs are per-source anyway
                self.inputs_manager.add(name, values, norm, optimizable=optimizable)   
        else:
            # Meanwhile, this configuration assumes that most of the model inputs are shared between different sources # since they are all share
            # the same atmospheric conditions, and only a few of them are source-specific (e.g. astrometry and photometry corrections)
            self.inputs_manager = InputsManagersUnion({
                'shared':  InputsManager(),
                'per_src': InputsManager()
            })
         
            def add_input(name: str, values: torch.Tensor, norm: DataTransform=Identity(), optimizable: bool=True, is_shared: bool=False):
                if is_shared:
                    self.inputs_manager.input_managers['shared'].add(name, values, norm, optimizable=optimizable)
                else:
                    self.inputs_manager.input_managers['per_src'].add(name, values, norm, optimizable=optimizable)

        N_wvl = len(self.λ_sim)
        N_src = self.model.N_src # number of simulated sources
        N_obs = self.model.N_obs # number of observations simulated (can be >1 only if multiple_obs=True)

        assert N_obs == 1 or self.multiple_obs, "Multiple observations >1 is only supported when multiple_obs=True"

        # Initialize normalizing transforms
        # Normalized parameters values are (approximately) distributed in the range between -1 and 1.
        # It helps with the convergence by avoiding extreme parameter values while PSF fitting or NNs training.
        # Normalization is ONLY applied when parameters are stacked in the single vector
        norm_F           = Uniform(a=0.0,   b=1.0)
        norm_bg          = Uniform(a=-5e-6, b=5e-6)
        norm_r0          = Uniform(a=0.08,  b=0.15)
        norm_L0          = Uniform(a=6,     b=34)
        norm_dxy         = Uniform(a=-1,    b=1)
        norm_J           = Uniform(a=0,     b=30)
        norm_J_aniso     = Uniform(a=1.0,   b=2.0) # the stretch factor of the kernel, >= 1 (1 = isotropic)
        norm_J_angle     = Uniform(a=-45,   b=45)
        norm_wing_frac   = Uniform(a=0,     b=0.05)
        norm_wing_width  = Uniform(a=1,     b=30)
        norm_dn          = Uniform(a=25,    b=50)
        norm_amp         = Uniform(a=0,     b=10)
        norm_b           = Uniform(a=0,     b=0.1)
        norm_alpha       = Uniform(a=-1,    b=10)
        norm_beta        = Uniform(a=0,     b=2)
        norm_ratio       = Uniform(a=0,     b=2)
        norm_wind_speed  = Uniform(a=0,     b=20)
        norm_F_λ_norm    = Uniform(a=0.5,   b=1.0)
        norm_LO          = Uniform(a=-20,   b=50)
        norm_theta       = Uniform(a=-np.pi/2, b=np.pi/2)
        norm_src_coords  = Uniform(a=-1.8e-5,  b=1.8e-5)
        norm_Cn2_profile = SoftmaxInv()
        norm_F_norm      = SafeLog10()
        
        # Add main PSF model parameters
        if self.use_splines:
            # Chromatic flux normalization correction shared by all PSFs
            add_input('F_ctrl',  torch.tensor([[1.0,]*self.N_wvl_ctrl]*N_obs),  norm_F,   is_shared=True)
            # Shared chromatic photometry bias correction
            add_input('bg_ctrl', torch.tensor([[0.0,]*self.N_wvl_ctrl]*N_obs),  norm_bg,  is_shared=True)
            # Precise per-source chromatic astrometry correction
            add_input('dx_ctrl', torch.tensor([[0.0,]*self.N_wvl_ctrl]*N_src),  norm_dxy, is_shared=False)
            add_input('dy_ctrl', torch.tensor([[0.0,]*self.N_wvl_ctrl]*N_src),  norm_dxy, is_shared=False) 
            # An auxiliary chromatic normalization factor. It's different from F and used to store chromatic flux crop factor due to finite
            # PSF size and chromatic core vs. wings flux ratio, Meanwhile F, is used to normalize the overall flux level of the PSF
            # across wavelengths due to its morphology
            add_input('F_norm_λ_ctrl', torch.tensor([[1.0,]*self.N_wvl_ctrl]*N_obs), norm=norm_F_λ_norm, optimizable=False, is_shared=True)  
        else:
            # Same stuff here, but without splines
            add_input('F',  torch.tensor([[1.0,]*N_wvl]*N_obs),  norm_F,   is_shared=True)
            add_input('bg', torch.tensor([[0.0,]*N_wvl]*N_obs),  norm_bg,  is_shared=True)
            add_input('dx', torch.tensor([[0.0,]*N_wvl]*N_src),  norm_dxy, is_shared=False)
            add_input('dy', torch.tensor([[0.0,]*N_wvl]*N_src),  norm_dxy, is_shared=False)
            add_input('F_norm_λ', torch.tensor([[1.0,]*N_wvl]*N_obs), norm=norm_F_λ_norm, optimizable=False, is_shared=True)

        # Enabling chromatic defocus means that chromatic PSF bluriness is attributed to chromatic defocus aberration only.
        # Thus, TT jitter is considered monochromatic in this case. Otherwise, this bluriness is "absorbed" by the chromatic jitter parameters.
        # The jitter width is always the single isotropic J; the kernel anisotropy is the separate achromatic stretch below
        for name in self.jitter_params:
            if self.chrom_defocus:
                add_input(name, torch.tensor([[25.0]]*N_obs), norm_J, is_shared=True) # If chromatic defocus is enabled, jitter is monochromatic
            elif self.use_splines:
                add_input(name+'_ctrl', torch.tensor([[25.0,]*self.N_wvl_ctrl]*N_obs), norm_J, is_shared=True)
            else:
                add_input(name, torch.tensor([[25.0]*N_wvl]*N_obs), norm_J, is_shared=True)
        if self.anisotropic_jitter:
            # Both achromatic, and both [N_obs, 1] so that they broadcast against the wavelength-sampled J in _resolve_jitter. A stretch applied
            # along the kernel's second axis (Jy = J * J_aniso), the width across it left at the isotropic J: 1.1 widens the jitter by 10 %
            add_input('J_aniso', torch.tensor([[1.0]]*N_obs), norm_J_aniso, is_shared=True)
            # [deg], rotation of the stretch axis from the image columns, in the sense of TipTorch.JitterKernel / WingKernel (J_aniso = 1 leaves
            # the kernel isotropic at any angle)
            add_input('J_angle', torch.tensor([[0.0]]*N_obs), norm_J_angle, is_shared=True)
        else:
            add_input('Jxy', torch.tensor([0.0]), norm_J, optimizable=False, is_shared=True) # essentially, this disables the TT jitter anisotropy

        if self.wing_kernel:
            # Flux fraction of the wing per wavelength (spline), fitted; its half-widths along and across the axis [px] and the axis angle
            # [deg, from the image columns] are dataset-wide constants (the fitter sets them, the calibrators take the medians of the fits),
            # so they are created non-optimizable: set them by assignment, or fit them with inputs_manager.set_optimizable
            if self.use_splines:
                add_input('wing_frac_ctrl', torch.tensor([[0.005,]*self.N_wvl_ctrl]*N_obs), norm_wing_frac, is_shared=True)
            else:
                add_input('wing_frac', torch.tensor([[0.005,]*N_wvl]*N_obs), norm_wing_frac, is_shared=True)
            add_input('wing_width',   torch.tensor([5.0]*N_obs), norm_wing_width, optimizable=False, is_shared=True)
            add_input('wing_width_t', torch.tensor([1.5]*N_obs), norm_wing_width, optimizable=False, is_shared=True)
            add_input('wing_angle',   torch.tensor([0.0]*N_obs), norm_J_angle,    optimizable=False, is_shared=True)
        
        # Von Kármán turbulence parameters
        add_input('r0', self.model.r0.detach().clone(), norm_r0, is_shared=True)
        add_input('L0', self.model.L0.detach().clone(), norm_L0, is_shared=True)

        if self.model_type != 'psfao':
            # HO WFSing error correction factor — only needed when physics PSDs are active
            add_input('dn',  torch.tensor([0.25]*N_obs),    norm_dn, is_shared=True)
            
            # Wind speed and direction are only accounted for the ground layer
            add_input('wind_speed_single', self.model.wind_speed[:,0].detach().clone().unsqueeze(-1), norm_wind_speed, is_shared=True)
            add_input('wind_dir_single', self.model.wind_dir[:,0].detach().clone().unsqueeze(-1), norm_wind_speed, optimizable=False, is_shared=True)
            add_input('Cn2_weights', self.model.Cn2_weights.detach().clone(), norm_Cn2_profile, optimizable=False, is_shared=True)
            
            # Sources directions within the FoV
            add_input('src_dirs_x', self.model.src_dirs_x.detach().clone(), norm=norm_src_coords, optimizable=False, is_shared=False)
            add_input('src_dirs_y', self.model.src_dirs_y.detach().clone(), norm=norm_src_coords, optimizable=False, is_shared=False)

        # Add Moffat PSD absorber's parameters (if Moffat regime is active)
        if self.model_type in ('hybrid', 'psfao'):
            add_input('b',     torch.tensor([0.0]*N_obs),  norm_b,     optimizable=True,  is_shared=True)
            add_input('ratio', torch.tensor([1.0]*N_obs),  norm_ratio, optimizable=False, is_shared=True)
            add_input('theta', torch.tensor([0.0]*N_obs),  norm_theta, optimizable=False, is_shared=True)
            
            if self.model_type == 'psfao':
                # Stronger Moffat component to fully replace the physical PSDs
                add_input('amp',   torch.tensor([1e-1]*N_obs),  norm_amp,   optimizable=True,  is_shared=True)
                add_input('alpha', torch.tensor([1.0]*N_obs),  norm_alpha, optimizable=True,  is_shared=True)
                add_input('beta',  torch.tensor([1.5]*N_obs),  norm_beta,  optimizable=True,  is_shared=True)
            else:
                # small Moffat component
                add_input('amp',   torch.tensor([1e-4]*N_obs), norm_amp,   optimizable=True,  is_shared=True)
                add_input('beta',  torch.tensor([2.5]*N_obs),  norm_beta,  optimizable=True,  is_shared=True)
                add_input('alpha', torch.tensor([2.0]*N_obs),  norm_alpha, optimizable=True,  is_shared=True)

        # Overall per-source flux scaling factor, can be used per-source for photometry fine tuning
        add_input('F_norm', torch.tensor([[1.0,]]*N_src), norm=norm_F_norm, optimizable=(not self.multiple_obs), is_shared=False)
        
        if self.LO_NCPAs:
            if isinstance(self.LO_basis, PixelmapBasis):
                # add_input('LO_coefs', torch.zeros([self.model.N_obs, self.LO_N_params**2]), norm_LO, is_shared=True)
                # self.phase_func = lambda x: self.LO_basis(x.view(self.model.N_obs, self.LO_N_params, self.LO_N_params))
                # self.OPD_func   = lambda x: x.view(self.model.N_obs, self.LO_N_params, self.LO_N_params)
                raise NotImplementedError('Pixelmap LO basis is not properly tested yet yet.')

            elif isinstance(self.LO_basis, ZernikeBasis) or isinstance(self.LO_basis, ArbitraryBasis):
                # The phase generation function is defined differently based on the different settings
                add_input('LO_coefs', torch.zeros([self.model.N_obs, self.LO_N_params]), norm_LO, is_shared=True)
                self.OPD_func = lambda x: self.LO_basis.compute_OPD(x.view(self.model.N_obs, self.LO_N_params))

                if self.chrom_defocus:
                    if self.use_splines:
                        add_input('chrom_defocus_ctrl', torch.tensor([[0.0,]*self.N_wvl_ctrl]*self.model.N_obs), norm_LO, optimizable=self.chrom_defocus, is_shared=True)
                    else:
                        add_input('chrom_defocus', torch.tensor([[0.0,]*N_wvl]*self.model.N_obs), norm_LO, optimizable=self.chrom_defocus, is_shared=True)

                    def phase_func(x, y):
                        # y: chromatic defocus [N_obs, n_λ] of whatever wavelength grid is being simulated (sparse grid, or a batch of the full one)
                        defocus_mode_id = 1 # the index of defocus mode given that 0 is the "phase bump" mode coefficient
                        n_λ = y.shape[-1]
                        coefs_chromatic = x.view(self.model.N_obs, self.LO_N_params).unsqueeze(1).repeat(1, n_λ, 1) # Add a λ dimension
                        coefs_chromatic[:, :, defocus_mode_id] += y.view(self.model.N_obs, n_λ) # add chromatic defocus
                        return self.LO_basis(coefs_chromatic)
                    
                    self.phase_func = phase_func
                else:
                    self.phase_func = lambda x, y: self.LO_basis(x.view(self.model.N_obs, self.LO_N_params))
            else:
                raise ValueError('Wrong LO type specified.')
        else:
            self.phase_func = None # No LO NCPAs simualted, so no need to generate phase maps

        self.inputs_manager.to(self.device)
        self.inputs_manager.to_float()
        
        _ = self.inputs_manager.stack()
        self.backup_manager = self.inputs_manager.copy()
        
        if self.multiple_obs:
            self.per_src_inputs_list = [p for p in self.inputs_manager.parameters]
        else:
            self.per_src_inputs_list = [p for p in self.inputs_manager.input_managers['per_src'].parameters]


    def reset_parameters(self):
        ''' Reset model input parameters to their initial values'''
        self.inputs_manager = self.backup_manager.copy()
    
    
    def get_optimizable_param_names(self):
        return self.inputs_manager.get_names(optimizable_only=True, flattened=False)


    def get_param_names(self):
        return self.inputs_manager.get_names(optimizable_only=False, flattened=False)


    def get_fixed_param_names(self):
        return list(set(self.get_param_names()) - set(self.get_optimizable_param_names()))


    def evaluate_splines(self, y_points, λ_grid):
        if y_points.shape[-1] != self.N_wvl_ctrl:
            raise ValueError(f"Number of control λs must match the last dimension of the input parameter values. Expected {self.N_wvl_ctrl}, got {y_points.shape[-1]}")
        
        if y_points.ndim <= 1:
            y_points = y_points.unsqueeze(0) # Ensure there's a batch dimension even when only one source is simulated
        
        spline = NaturalCubicSpline(natural_cubic_spline_coeffs(t=self.λ_ctrl_norm, x=y_points.T))
        return spline.evaluate(λ_grid).T


    def _resolve_jitter(self, x_dict, J_holder=None):
        """
        Compose TipTorch's (Jx, Jy, Jxy) from the wrapper's jitter inputs, in place.

        The kernel is the isotropic TT jitter J [mas] stretched by the dimensionless coefficient J_aniso along the axis at the angle J_angle
        [deg]: Jx = J across the axis, Jy = J * J_aniso along it, Jxy = J_angle -- TipTorch.JitterKernel rotates the (Jx, Jy) axes by Jxy in the
        IMAGE frame, where the kernel is built (it does not turn with the pupil angle), so J_angle = 0 stretches along the image columns like the
        wing at wing_angle = 0, and J_aniso = 1 gives the isotropic kernel back at any J_angle. J is the only chromatic entry of the kernel: the
        stretch is an instrument-frame ellipticity of the PSF, not a wavelength-dependent blur (see the anisotropic_jitter constructor flag).

        J_holder is where J lives: x_dict by default, or the full-grid dictionary of SimulateSpectralRange once J has been evaluated on the whole
        MUSE spectrum -- Jx / Jy are built there so that they are sliced per wavelength batch like the other polychromatic entries, while
        J_aniso / J_angle stay in x_dict with the other achromatic entries. Everything is reshaped to [N_obs, n_λ] and [N_obs, 1]: the inputs
        manager stores the achromatic entries as [N_obs, 1], but unstacking an optimizer vector squeezes a width-1 entry down to [N_obs].
        """
        N_obs    = self.model.N_obs
        J_holder = x_dict if J_holder is None else J_holder
        
        J = J_holder['J'].reshape(N_obs, -1) # [N_obs, n_λ], or [N_obs, 1] when the jitter is achromatic (chrom_defocus regime)
        J_holder['Jx'] = J
        J_holder['Jy'] = J * x_dict['J_aniso'].reshape(N_obs, 1) if self.anisotropic_jitter else J
        if self.anisotropic_jitter:
            x_dict['Jxy'] = x_dict['J_angle'].reshape(N_obs, 1)
        # Otherwise Jxy is the non-optimizable zero input already sitting in x_dict, and the kernel stays isotropic


    def forward(self, x_dict=None, src_ids=None, include_list=None, update_params=True):
        # TODO: add logic to limit the maximum number of simulated sources
        # TODO: pad individual inputs when simulating less sources than model.N_src
        
        need_update = True and update_params
        
        if x_dict is None:
            x_dict = self.inputs_manager.to_dict()
            need_update = False
    
        # Select a subset of sources to simulate
        if src_ids is not None:
            if self.multiple_obs:
                raise warn("Source selection is not implemented yet for multiple observations case. All sources will be simulated.")
                #TODO: why isn't it possible? -> because then, the entire TipTorch's config must be changed. Doable but meh, maybe later
            else:
                for key in self.per_src_inputs_list:
                    x_dict[key] = x_dict[key][src_ids]
                    if x_dict[key].dim() <= 1: # When only one src is simulated, keep the batch dimension for consistency
                        x_dict[key] = x_dict[key].unsqueeze(0)

        # Evaluate all polychromatic quantities at the simulated wavelengths using the spline representation
        if self.use_splines:
            for entry in self.polychromatic_params:
                if entry+'_ctrl' in x_dict:
                    x_dict[entry] = self.evaluate_splines(x_dict[entry+'_ctrl'], self.λ_sim_normed)

        self._resolve_jitter(x_dict)
        
        # Create a per-layer wind profile assuming there is no wind outside the ground layer
        if 'wind_speed_single' in x_dict:
            x_dict['wind_speed'] = torch.nn.functional.pad(x_dict['wind_speed_single'].view(-1, 1), (0, self.model.N_L - 1))
            
        if 'wind_dir_single' in x_dict:
            x_dict['wind_dir'] = torch.nn.functional.pad(x_dict['wind_dir_single'].view(-1, 1), (0, self.model.N_L - 1))

        x_ = { key: x_dict[key] for key in include_list } if include_list is not None else x_dict
        
        chrom_defocus = x_dict['chrom_defocus'] if self.chrom_defocus else None

        phase_ = self.phase_func(x_dict['LO_coefs'], chrom_defocus) if self.LO_NCPAs else None

        if need_update:
            # Update inputs manager based of x_dict inputs
            self.update_manager_params(x_dict, src_ids=src_ids)
        
        return self.model(x_, None, phase=phase_)


    __call__ = forward


    def __getitem__(self, item):
        return self.inputs_manager[item]
    
    
    def __setitem__(self, key, value):
        self.inputs_manager[key] = value
    
    
    def SetWavelengths(self, wavelengths: torch.Tensor, refresh_static_OTF=False):
        # Cheap pointer check first (same memory and layout → same values, no GPU sync needed). The shape is part of it: a view of the
        # current wavelengths (e.g. the first three of them) starts at the same address
        if self.λ_sim.data_ptr() == wavelengths.data_ptr() and self.λ_sim.shape == wavelengths.shape and self.λ_sim.stride() == wavelengths.stride():
            return
        # Fallback value check - forces a CUDA sync, but only reached for distinct tensor objects
        if self.λ_sim.shape == wavelengths.shape and \
            torch.allclose(wavelengths.flatten(), self.λ_sim.flatten(), atol=1e-12):
            return

        self.model.SetWavelengths(wavelengths, refresh_static_OTF)
        self.λ_sim = wavelengths
        if self.use_splines:
            self.λ_sim_normed = self.norm_wvl(self.λ_sim) # [0...1], simulated wavelengths normalized to [0...1] range for spline evaluation


    def SetImageSize(self, img_size: int):
        # Compare values to avoid unnecessary updates
        if self.model.N_pix == img_size:
            return
        self.model.SetImageSize(img_size)
    
    
    def _spectral_range_indices(self, λ_min=None, λ_max=None) -> tuple[torch.Tensor, torch.Tensor]:
        ''' The slices of the full MUSE NFM spectrum within [λ_min, λ_max] ('None' = the respective end): λ_range [N_λ_range] and their positions in λ_full '''
        λ_lo = self.λ_full.min().item() if λ_min is None else λ_min
        λ_hi = self.λ_full.max().item() if λ_max is None else λ_max

        mask = (self.λ_full >= λ_lo) & (self.λ_full <= λ_hi)
        if mask.sum() == 0:
            raise ValueError(f"No wavelength slices found in [{λ_lo}, {λ_hi}]. Check units.")

        return self.λ_full[mask], mask.nonzero(as_tuple=True)[0]


    def _resolve_src_ids(self, src_ids) -> list[int]:
        ''' The sources to simulate as a list of ids: 'None' selects all of them, an int a single one '''
        if src_ids is None:
            return list(range(self.model.N_src))
        if isinstance(src_ids, int):
            return [src_ids]
        return list(src_ids)


    @torch.no_grad()
    def _simulate_slices(self, global_indices, src_ids_list, λ_batch_size, sequential, verbose, store, src_batch_size=None) -> None:
        '''
        Core of the full-spectrum simulation. Simulates the slices 'global_indices' of λ_full (any increasing subset of it) in batches of
        'λ_batch_size' slices and hands every simulated batch over to store(src_sl, out_sl, PSFs): PSFs [n_src, n_λ, N_pix, N_pix] lives on
        self.device and holds the sources src_ids_list[src_sl] at the slices global_indices[out_sl]. The batches come in increasing λ order,
        with the sources one at a time when 'sequential' (src_sl = slice(i, i+1)), all together otherwise (src_sl = slice(0, N_src_sim)),
        or 'src_batch_size' of them at a time when it is given (it overrides 'sequential'; the memory of a forward call grows with
        sources x slices). The sparse-grid state of the model is restored afterwards.
        '''
        λ_range   = self.λ_full[global_indices]
        N_src_sim = len(src_ids_list)
        _N_src    = self.model.N_src

        # ── 1. Build the fully-evaluated model inputs dict ─────────────────────────────
        x_dict = self.inputs_manager.to_dict()
        x_dict_λ_full = {}
        # Chromatic defocus of the sparse grid, to restore the static OTF of the sparse grid at the end
        chrom_defocus_sparse = self.evaluate_splines(x_dict['chrom_defocus_ctrl'], self.λ_sim_normed) if (self.chrom_defocus and 'chrom_defocus_ctrl' in x_dict) \
                               else (x_dict.get('chrom_defocus') if self.chrom_defocus else None)

        for entry in self.polychromatic_params:
            if entry + '_ctrl' in x_dict:
                x_dict_λ_full[entry] = self.evaluate_splines(x_dict[entry + '_ctrl'], self.λ_full_normed)
                x_dict.pop(entry + '_ctrl')

        # Jitter: the chromatic J has just been evaluated on the full grid and lives in x_dict_λ_full together with the Jx / Jy built from it
        # (so that they get sliced per wavelength batch), the achromatic entries (the J of the chromatic-defocus regime, J_aniso, J_angle) in x_dict
        self._resolve_jitter(x_dict, J_holder=x_dict_λ_full if 'J' in x_dict_λ_full else x_dict)

        if 'wind_speed_single' in x_dict:
            x_dict['wind_speed'] = torch.nn.functional.pad(x_dict['wind_speed_single'].view(-1, 1), (0, self.model.N_L - 1))
            x_dict.pop('wind_speed_single')

        if 'wind_dir_single' in x_dict:
            x_dict['wind_dir'] = torch.nn.functional.pad(x_dict['wind_dir_single'].view(-1, 1), (0, self.model.N_L - 1))
            x_dict.pop('wind_dir_single')

        # Static phase of the SPARSE grid (restored at the end); the full-grid batches get their own phase in the loop below
        phase_ = self.phase_func(x_dict['LO_coefs'], chrom_defocus_sparse) if self.LO_NCPAs else None

        x_dict.update(x_dict_λ_full)

        per_src_params       = [p.replace('_ctrl', '') for p in self.inputs_manager.input_managers['per_src'].to_dict().keys()]
        polychromatic_params = list(x_dict_λ_full.keys())

        # Shared non-chromatic entries - constant across λ and sources
        x_ = { key: x_dict[key] for key in x_dict if key not in per_src_params and key not in polychromatic_params }

        # ── 2. Wavelength batches ──────────────────────────────────────────────────
        N_λ_range    = len(λ_range)
        out_batches  = [slice(i, min(i + λ_batch_size, N_λ_range)) for i in range(0, N_λ_range, λ_batch_size)]
        _initial_wvl = self.λ_sim.clone()

        if verbose:
            from tqdm import tqdm
            pbar = tqdm(total=N_λ_range, desc='Simulating spectral range')

        # ── 3. PSF simulation loop ──────────────────────────────────────────────────
        # Sources per forward call
        n_per_call  = (1 if sequential else N_src_sim) if src_batch_size is None else max(1, min(int(src_batch_size), N_src_sim))
        src_batches = [slice(i, min(i + n_per_call, N_src_sim)) for i in range(0, N_src_sim, n_per_call)]

        try:
            for out_sl in out_batches:
                global_sl = global_indices[out_sl]
                λ_batch   = λ_range[out_sl]

                if verbose:
                    pbar.update(len(λ_batch))

                for entry in polychromatic_params:
                    x_[entry] = x_dict[entry][..., global_sl]

                for i, src_sl in enumerate(src_batches):
                    n_src = src_sl.stop - src_sl.start
                    if i == 0:
                        # The grids of the batch. When LO NCPAs are active, ComputeStaticOTF(phase) below immediately overwrites
                        # the diffraction-limited static OTF; skip the wasted pupil FFT inside SetWavelengths.
                        self.model.N_src = n_src
                        self.model.SetWavelengths(λ_batch, refresh_static_OTF=not self.LO_NCPAs)
                        # LO NCPAs induced phase error is shared between all sources, but varies with λ
                        if self.LO_NCPAs:
                            cd_batch = x_dict['chrom_defocus'][..., global_sl] if self.chrom_defocus else None
                            self.model.ComputeStaticOTF(self.phase_func(x_dict['LO_coefs'], cd_batch))
                    elif n_src != self.model.N_src:
                        # A last, smaller batch of sources: the tensors sized by the number of sources are rebuilt, the static OTF
                        # of these wavelengths is kept
                        self.model.N_src = n_src
                        self.model.SetWavelengths(λ_batch, refresh_static_OTF=False)

                    ids = src_ids_list[src_sl]
                    for entry in per_src_params:
                        x_[entry] = (x_dict[entry][ids, :][:, global_sl] if entry in polychromatic_params else x_dict[entry][ids, ...])

                    store(src_sl, out_sl, self.model(x_, None, None))

        finally:
            # ── 4. Restore sparse model state ──────────────────────────────────────────────
            self.model.N_src = _N_src
            # Call self.model.SetWavelengths directly to bypass the early-return guard in
            # NFMWrapper.SetWavelengths: the loop updated self.model's grids directly without
            # going through the wrapper, so self.λ_sim still holds the original sparse values
            # while self.model is configured for the last λ-batch.
            self.model.SetWavelengths(_initial_wvl, refresh_static_OTF=not self.LO_NCPAs)

            if self.LO_NCPAs:
                self.model.ComputeStaticOTF(phase_)

            if verbose:
                pbar.close()

        # NOTE: no torch.cuda.empty_cache() here on purpose. When SimulateSpectralRange is
        # called repeatedly (e.g. from disentangle_flux_batched), the per-call sync
        # dominates the total run-time. Callers that need to release the cached VRAM can
        # invoke torch.cuda.empty_cache() themselves after the whole loop is done.


    @torch.no_grad()
    def SimulateSpectralRange(
        self,
        λ_min        = None,
        λ_max        = None,
        src_ids      = None,
        λ_batch_size = 100,
        sequential   = True,
        verbose      = False,
        force_cpu    = True,
        src_batch_size = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        Simulate PSFs over a sub-range (or the full range) of the MUSE NFM spectrum.

        Parameters
        ----------
        λ_min, λ_max : float or None
            Wavelength bounds (same units as 'self.λ_full', i.e. metres); 'None' falls back to the respective end of the full spectrum.
        src_ids : int | list[int] | None
            Sources to simulate.  'None' simulates all sources.
        λ_batch_size : int
            Number of wavelength slices per forward pass.
        sequential : bool
            If 'True' (default) simulate one source at a time - lower VRAM, slower for large source counts.
            If 'False' simulate all selected sources in a single forward call per λ-batch - faster but VRAM scales with N_src_sim.
        verbose : bool
            Show a tqdm progress bar over wavelength slices.
        force_cpu : bool
            Store the output tensor on CPU to avoid VRAM overflow.
        src_batch_size : int or None
            Sources per forward call, instead of one ('sequential') or all of them: VRAM scales with src_batch_size x λ_batch_size.

        Returns
        -------
        PSFs_out : torch.Tensor  [N_src_sim, N_λ_range, N_pix, N_pix]
        λ_range  : torch.Tensor  [N_λ_range]  - the wavelengths that were simulated
        '''
        λ_range, global_indices = self._spectral_range_indices(λ_min, λ_max)
        src_ids_list = self._resolve_src_ids(src_ids)

        device   = torch.device('cpu') if force_cpu else self.device
        PSFs_out = torch.zeros((len(src_ids_list), len(λ_range), self.model.N_pix, self.model.N_pix), device=device)

        def store(src_sl, out_sl, PSFs):
            PSFs_out[src_sl, out_sl] = PSFs.cpu() if force_cpu else PSFs

        self._simulate_slices(global_indices, src_ids_list, λ_batch_size, sequential, verbose, store, src_batch_size)

        return PSFs_out, λ_range   # [N_src_sim, N_λ_range, N_pix, N_pix], [N_λ_range]


    def SimulateFullSpectrum(self, src_ids=None, λ_batch_size=100, verbose=False, force_cpu=True) -> torch.Tensor:
        '''Backward-compatible wrapper - calls SimulateSpectralRange over the full spectrum.'''
        PSFs, _ = self.SimulateSpectralRange(
            src_ids=src_ids, λ_batch_size=λ_batch_size,
            sequential=True, verbose=verbose, force_cpu=force_cpu,
        )
        return PSFs


    @staticmethod
    def _interpolation_nodes(N_slices: int, λ_stride: int) -> torch.Tensor:
        '''
        Positions of the slices that SimulateSpectralRangeInterpolated simulates among N_slices consecutive ones: every λ_stride-th slice, the
        comb centred so that the slices left beyond the first and the last node differ in number by at most one (they are extrapolated); a
        comb on both ends is used when it exists (N_slices - 1 divisible by λ_stride). For the 3681 MUSE NFM slices (9 x 409) and
        λ_stride = 3**N, the nodes are the central slices of the blocks of λ_stride slices: 1227 nodes for 3 (one slice extrapolated at either
        end), 409 for 9 (four slices). At least two nodes: the two ends of the range for a stride longer than the range.
        '''
        if λ_stride <= 1 or N_slices <= 2:
            return torch.arange(N_slices)
        nodes = torch.arange(((N_slices - 1) % λ_stride) // 2, N_slices, λ_stride)
        return nodes if nodes.numel() >= 2 else torch.tensor([0, N_slices - 1])


    def _range_interpolation_nodes(self, global_indices: torch.Tensor, λ_stride: int) -> torch.Tensor:
        '''
        The nodes (indices in λ_full) that interpolate the consecutive slices global_indices of λ_full: the nodes of the whole spectrum
        (_interpolation_nodes) inside the range, plus the nearest one on either side of it. A sub-range thus gets the slices of the whole
        spectrum, whatever its bounds (e.g. the wavelength batches of a disentangling); only the slices beyond the first and the last node
        of the whole spectrum are extrapolated. At least two nodes.
        '''
        comb = self._interpolation_nodes(len(self.λ_full), λ_stride).to(global_indices.device)
        lo = int((comb <= global_indices[0]).sum()) - 1 # the last node at or before the start of the range
        hi = int((comb < global_indices[-1]).sum())     # the first node at or after its end
        lo = min(max(lo, 0), comb.numel() - 2)
        hi = min(max(hi, lo + 1), comb.numel() - 1)
        return comb[lo:hi + 1]


    @torch.no_grad()
    def SimulateSpectralRangeInterpolated(
        self,
        λ_min         = None,
        λ_max         = None,
        src_ids       = None,
        λ_stride      = 3,
        λ_batch_size  = 100,
        sequential    = True,
        verbose       = False,
        force_cpu     = True,
        interpolation = 'linear',
        src_batch_size = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        Approximation of SimulateSpectralRange: only every λ_stride-th slice of the spectrum is simulated (the nodes, see
        _interpolation_nodes), the PSFs of the slices in between are interpolated along the wavelength. Over the 3681 slices of the full
        MUSE NFM spectrum, λ_stride = 3**N simulates 1227 (N = 1) or 409 (N = 2) slices. The output is laid out as the one of
        SimulateSpectralRange, with all the slices of the range. The node slices are exact (TipTorch simulates every wavelength on the grid
        of the whole spectrum, whatever the batch); the slices beyond the first and the last node of the spectrum are extrapolated,
        (λ_stride - 1) / 2 of them at either end for an odd stride that divides the spectrum.

        The nodes are those of the whole spectrum whatever [λ_min, λ_max] (_range_interpolation_nodes): a sub-range is the corresponding
        part of the full-spectrum result, up to the batching floor of the simulation (~1e-7). A range with no more slices than nodes is
        simulated exactly.

        The interpolation runs on self.device batch by batch, as the nodes are simulated: no cube of nodes is kept, only the output is moved
        to the CPU (force_cpu), as in SimulateSpectralRange.

        Parameters
        ----------
        λ_min, λ_max, src_ids, sequential, verbose, force_cpu, src_batch_size :
            As in SimulateSpectralRange.
        λ_stride : int
            One simulated slice per λ_stride slices (1 = SimulateSpectralRange).
        λ_batch_size : int
            Number of simulated (node) slices per forward pass, at least 2.
        interpolation : str
            Interpolation along the wavelength between the nodes, only 'linear' for now.

        Returns
        -------
        PSFs_out : torch.Tensor  [N_src_sim, N_λ_range, N_pix, N_pix]
        λ_range  : torch.Tensor  [N_λ_range]  - all the wavelengths of the range, simulated and interpolated
        '''
        if interpolation != 'linear':
            raise NotImplementedError(f"Only the 'linear' interpolation is implemented so far, got '{interpolation}'.")
        if int(λ_stride) != λ_stride or λ_stride < 1:
            raise ValueError(f"λ_stride must be a positive integer, got {λ_stride}.")

        λ_range, global_indices = self._spectral_range_indices(λ_min, λ_max)
        N_λ_range    = len(λ_range)
        nodes_global = self._range_interpolation_nodes(global_indices, int(λ_stride)) if λ_stride > 1 else global_indices
        N_nodes      = nodes_global.numel()

        if N_nodes >= N_λ_range: # nothing to gain: every slice is simulated
            return self.SimulateSpectralRange(λ_min, λ_max, src_ids, λ_batch_size, sequential, verbose, force_cpu, src_batch_size)

        # Positions of the nodes relative to the range: the outer two may lie outside of it (negative, or beyond its last slice)
        nodes = (nodes_global - global_indices[0]).cpu()

        # Interval (nodes[k], nodes[k+1]] of every slice of the range, k clamped to the first / last interval for the slices outside of
        # the nodes (their weight leaves [0, 1]: linear extrapolation). The MUSE NFM grid is uniform, so the slice positions are the
        # wavelengths up to an affine map: interpolating over them is interpolating in λ, with exact weights (1 on the nodes)
        positions = torch.arange(N_λ_range)
        k = (torch.searchsorted(nodes, positions) - 1).clamp(0, N_nodes - 2)
        w = (positions - nodes[k]) / (nodes[k + 1] - nodes[k])
        k = k.to(self.device)
        w = w.to(self.device).view(1, -1, 1, 1)

        src_ids_list = self._resolve_src_ids(src_ids)
        device       = torch.device('cpu') if force_cpu else self.device
        PSFs_out     = torch.zeros((len(src_ids_list), N_λ_range, self.model.N_pix, self.model.N_pix), device=device)
        # The last node of the previous batch, per source: it opens the first interval of the next batch
        last_node    = torch.zeros((len(src_ids_list), 1, self.model.N_pix, self.model.N_pix), device=self.device)
        nodes_list   = nodes.tolist()

        def store(src_sl, out_sl, PSFs):
            # PSFs: the nodes out_sl of the sources src_sl. Fills the slices from the one after the previous batch's last node (from the
            # start of the range for the first batch) up to this batch's last node (to the end of the range for the last batch)
            first, stop = out_sl.start, out_sl.stop
            if first == 0:
                PSFs_nodes, k_0, t_0 = PSFs, 0, 0
            else:
                PSFs_nodes, k_0, t_0 = torch.cat([last_node[src_sl], PSFs], dim=1), first - 1, max(nodes_list[first - 1] + 1, 0)
            t_1 = min(nodes_list[stop - 1] + 1, N_λ_range) if stop < N_nodes else N_λ_range
            last_node[src_sl] = PSFs[:, -1:]
            if t_1 <= t_0:
                return

            k_local = k[t_0:t_1] - k_0
            PSFs_interp = torch.lerp(PSFs_nodes[:, k_local], PSFs_nodes[:, k_local + 1], w[:, t_0:t_1])
            PSFs_out[src_sl, t_0:t_1] = PSFs_interp.cpu() if force_cpu else PSFs_interp

        # At least two nodes in the first batch, to extrapolate the slices before the first node
        self._simulate_slices(nodes_global, src_ids_list, max(int(λ_batch_size), 2), sequential, verbose, store, src_batch_size)

        return PSFs_out, λ_range   # [N_src_sim, N_λ_range, N_pix, N_pix], [N_λ_range]


    @torch.no_grad()
    def RenderPSFAtDirection(
        self,
        dir_x = None,
        dir_y = None,
        *,
        full_spectrum = False,
        λ_batch_size  = 100,
        force_cpu     = True,
        verbose       = False,
        λ_stride      = 1,
    ) -> torch.Tensor:
        '''
        Render a single raw PSF at an arbitrary angular field position, independent
        of the sources currently registered in the inputs manager. Available only in
        the single-OB regime (multiple_obs=False).

        The returned PSF is the bare TipTorch output at source-0's slot with the
        requested direction temporarily injected; NO chromatic flux normalisation
        (F_norm_λ crop factor), per-source F_norm scaling, or source spectrum is
        applied here — those are the caller's responsibility.

        Parameters
        ----------
        dir_x, dir_y : float or torch.Tensor, optional
            Source direction in radians along the two field axes. If the PSF model
            has no field-dependent state (e.g. 'psfao' regime, which lacks
            'src_dirs_x' / 'src_dirs_y'), both arguments are ignored.
            If None, the currently configured direction of source 0 is reused.
        full_spectrum : bool
            Simulate over the full MUSE-NFM spectrum instead of the current sparse
            wavelength grid.
        λ_batch_size, force_cpu, verbose :
            Forwarded to SimulateSpectralRange when full_spectrum=True.
        λ_stride : int
            With full_spectrum=True: one simulated slice per λ_stride slices, the others interpolated
            (SimulateSpectralRangeInterpolated); 1 simulates every slice.

        Returns
        -------
        PSF : torch.Tensor  [N_λ, N_pix, N_pix]
        '''
        if self.multiple_obs:
            raise NotImplementedError("RenderPSFAtDirection only supports the single-OB regime (multiple_obs=False).")

        # Field-dependent state exists only for physics-based / hybrid regimes
        param_names   = self.get_param_names()
        has_field_dep = ('src_dirs_x' in param_names) and ('src_dirs_y' in param_names)

        # Temporarily override source-0 direction; restored in finally-block
        x_backup = y_backup = None
        if has_field_dep and (dir_x is not None or dir_y is not None):
            src_dirs_x = self.inputs_manager['src_dirs_x']
            src_dirs_y = self.inputs_manager['src_dirs_y']
            x_backup = src_dirs_x[0:1].clone()
            y_backup = src_dirs_y[0:1].clone()
            if dir_x is not None:
                src_dirs_x[0:1] = float(dir_x) if not torch.is_tensor(dir_x) else dir_x.reshape(x_backup.shape).to(x_backup)
            if dir_y is not None:
                src_dirs_y[0:1] = float(dir_y) if not torch.is_tensor(dir_y) else dir_y.reshape(y_backup.shape).to(y_backup)

        try:
            if full_spectrum:
                PSFs, _ = self.SimulateSpectralRangeInterpolated(
                    src_ids      = 0,
                    λ_stride     = λ_stride,
                    λ_batch_size = λ_batch_size,
                    sequential   = True,
                    verbose      = verbose,
                    force_cpu    = force_cpu,
                )
                return PSFs[0]  # [N_λ_full, N_pix, N_pix]
            else:
                return self.forward(src_ids=0)[0]  # [N_λ_sim, N_pix, N_pix]
        finally:
            if x_backup is not None:
                self.inputs_manager['src_dirs_x'][0:1] = x_backup
            if y_backup is not None:
                self.inputs_manager['src_dirs_y'][0:1] = y_backup


    @torch.no_grad()
    def ComputeStrehl(self):
        ''' Computes Strehl ratio (SR) across the simulated wavelengths for the on-axis PSF '''
        # Back-up the original coordinates
        coords_backup = ( self.inputs_manager['src_dirs_x'].clone(), self.inputs_manager['src_dirs_y'].clone() )
        # Assume on-axis PSF for computing the ratio
        self.inputs_manager['src_dirs_x'] *= 0.0
        self.inputs_manager['src_dirs_y'] *= 0.0
        # compute only for the first source ignoring the field variability (just for speed's sake)  
        PSFs_pred = self.forward(src_ids=0)
        # Restore the original coordinates
        self.inputs_manager['src_dirs_x'], self.inputs_manager['src_dirs_y'] = coords_backup

        PSF_DL = self.model.DLPSF() # compute diffraction limited PSF
        
        Strehl_vs_λ = PSFs_pred[0,...].amax(dim=(-2,-1)) / PSF_DL[0,...].amax(dim=(-2,-1))
        return Strehl_vs_λ
