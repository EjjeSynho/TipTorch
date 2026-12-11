#%%
"""
PSD-level comparison of TipTorch against P3's `fourierModel` on the MUSE NFM LTAO configuration
(`DATA_FOLDER/parameter_files/muse_ltao.ini`).

Compared term by term, on P3's spatial-frequency grid:
  - the six PSD contributors: fitting, aliasing, WFS noise, spatio-temporal, chromatism, differential refraction;
  - the tomographic reconstructor and the layer / DM projectors (W_tomo, W_alpha, P_beta_DM, P_beta_L, freq_t);
  - the P3-style error terms of `TipTorch` (`PSD_include` entries 'tilt filter', 'focus error', 'extra error', 'wind shake')
    against P3's `TiltFilter`, `FocusFilter`, `extraErrorPSD` and `windShakePSD`.
  - SLAO (TIPTOP's perfTest/ERIS_LGS.ini, one LGS at 90 km, plus two off-axis science sources): the cone-effect PSD against P3's
    `focalAnisoplanatismPSD` inside the AO-corrected area, the anisoplanatism of the non-tomographic spatio-temporal PSD against
    P3's `spatioTemporalPSD` and `anisoplanatismPSD`;
  - MCAO (TIPTOP's perfTest/MAVIStest.ini, 8 LGS, 9 pointings): the cone-effect PSD (volume not sensed by the LGS WFSs) against
    P3's `mcaoWFsensConePSD`.

TipTorch's oversampling is tuned so that its odd PSD grid has the same frequency step as P3's even grid with the DC on
the same pixel (nOtf = 1153 vs 1152 here); TipTorch maps are compared after dropping their last row and column.

Requirements: the `TipTop` conda env (P3 installed with CuPy), the MUSE LTAO parameter file and the VLT pupil calibration
in the TipTorch data folder, and the astro-tiptop checkouts (`TipTop_path` in project_config.json) for the wind-shake
temporal PSD FITS and the perfTest configurations. Runtime about one minute on a GPU.

Run `python tests/tiptop/PSD_comparison_with_P3.py` for the checks and the figures (saved to tests/runs/PSD_comparison/, shown
unless `--no-plots` is given), or execute the `#%%` cells interactively. The `test_*` functions also work under pytest.
"""

import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
from astropy.io import fits

from tiptorch._config import DATA_FOLDER, default_device, default_torch_type, project_settings
from tiptorch.PSF_models.TipTorch import TipTorch
from tiptorch.managers.config_manager import ConfigManager
from tiptorch.tools.tiptop_integration import circular_pupil

ASTRO_TIPTOP = Path(project_settings['TipTop_path'])
for repo in ('TIPTOP', 'P3', 'MASTSEL', 'SYMAO', 'SEEING'): # the astro-tiptop checkouts, importable without installing them
    if str(ASTRO_TIPTOP / repo) not in sys.path:
        sys.path.insert(0, str(ASTRO_TIPTOP / repo))

PATH_INI      = DATA_FOLDER / 'parameter_files' / 'muse_ltao.ini'
WIND_PSD_FILE = ASTRO_TIPTOP / 'TIPTOP' / 'tiptop' / 'data' / 'morfeo_windshake8ms_psd_2022_1k.fits'
PERF_TEST     = ASTRO_TIPTOP / 'TIPTOP' / 'tiptop' / 'perfTest'
OUTPUT        = (Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()) / 'runs' / 'PSD_comparison'
SHOW_PLOTS    = '--no-plots' not in sys.argv

PSD_TERMS      = ['fitting', 'aliasing', 'WFS noise', 'spatio-temporal', 'chromatism', 'diff. refract']
EXTRA_ERROR    = dict(rms_nm=60.0, exponent=-2.0, k_min=0.0, k_max=0.0) # [telescope] extraErrorNm / Exp / Min / Max
FOCUS_ERROR_NM = 30.0


# ------------------------------------------------ Models ------------------------------------------------
def host(x):
    ''' CuPy / NumPy / torch input as a real NumPy array '''
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().real
    return np.asarray(x.get() if hasattr(x, 'get') else x).real


@lru_cache(maxsize=1)
def build_models():
    ''' P3 fourierModel and a TipTorch model of the same configuration, with TipTorch's frequency step matched to P3's '''
    from p3.aoSystem.fourierModel import fourierModel

    content = PATH_INI.read_text().replace('$CALIBRATIONS_PATH$', '/aoSystem/data/') # P3 resolves calibrations inside its own package
    fd, temp_ini = tempfile.mkstemp(suffix='.ini', dir=PATH_INI.parent)
    with os.fdopen(fd, 'w') as stream:
        stream.write(content)
    try:
        P3 = fourierModel(temp_ini, path_root=None, calcPSF=False, verbose=False, display=False, getErrorBreakDown=False,
                          getFWHM=False, getEncircledEnergy=False, getEnsquaredEnergy=False, displayContour=False)
    finally:
        os.remove(temp_ini)
    P3.ao.tel.extraErrorNm, P3.ao.tel.extraErrorExp = EXTRA_ERROR['rms_nm'], EXTRA_ERROR['exponent']
    P3.ao.tel.extraErrorMin, P3.ao.tel.extraErrorMax = EXTRA_ERROR['k_min'], EXTRA_ERROR['k_max']
    P3.ao.windPsdFile = str(WIND_PSD_FILE)

    manager = ConfigManager()
    config = manager.Convert(manager.Load(str(PATH_INI)), framework='pytorch', device=default_device, dtype=default_torch_type)
    model = TipTorch(AO_config=config, AO_type='LTAO', norm_regime=None, device=default_device, oversampling=1, retain_PSDs=True)
    # P3 samples the PSD at kRef times Nyquist: give TipTorch the same step, which makes its odd grid one pixel larger than P3's
    model.oversampling = float(host(P3.freq.k_).min() / model.sampling_factor.max().item()) * 1.001
    model.Update(grids=True, pupils=True, tomography=True)
    model.ComputePSD() # fills model.PSDs (half grids, rad² at the atmosphere wavelength) and the tomographic operators
    assert model.nOtf == P3.freq.nOtf + 1, (model.nOtf, P3.freq.nOtf)
    return P3, model


def _tiptop_models(ini, N_src, pupil_resolution, obscuration, replace=None, **P3_kwargs):
    ''' P3 fourierModel and a TipTorch model built from a TIPTOP perfTest configuration (optionally edited), with TipTorch's grid one pixel larger than P3's '''
    from p3.aoSystem.fourierModel import fourierModel

    content = Path(ini).read_text()
    if replace is not None:
        assert replace[0] in content, replace[0]
        content = content.replace(*replace)
    fd, temp_ini = tempfile.mkstemp(suffix='.ini')
    with os.fdopen(fd, 'w') as stream:
        stream.write(content)
    try:
        P3 = fourierModel(temp_ini, calcPSF=False, verbose=False, display=False, computeFocalAnisoCov=False, **P3_kwargs)
        manager = ConfigManager()
        config = manager.Load(temp_ini)
    finally:
        os.remove(temp_ini)
    config['NumberSources'] = N_src
    config = manager.Convert(config, framework='pytorch', device=default_device, dtype=default_torch_type)
    pupil = circular_pupil(pupil_resolution, obscuration, device=default_device, dtype=default_torch_type)
    model = TipTorch(AO_config=config, norm_regime=None, device=default_device, retain_PSDs=True, pupil=pupil)
    if model.nOtf != P3.freq.nOtf + 1: # Nyquist-oversampled detectors: TipTorch's odd grid is one pixel smaller than P3's even one, enlarge the field instead
        model.SetImageSize(model.N_pix + 2)
    assert model.nOtf == P3.freq.nOtf + 1 and model.nOtf_AO == P3.freq.resAO, (model.nOtf, P3.freq.nOtf, model.nOtf_AO, P3.freq.resAO)
    return P3, model


@lru_cache(maxsize=1)
def build_SLAO_models():
    ''' ERIS_LGS (one LGS at 90 km) with two extra science sources: 10" along the diagonal and 10" along x '''
    P3, model = _tiptop_models(PERF_TEST / 'ERIS_LGS.ini', 3, 128, 0.16, getErrorBreakDown=True,
                               replace=('Zenith = [0.0]\nAzimuth = [0.0]\n\n[sources_HO]', 'Zenith = [0.0, 10.0, 10.0]\nAzimuth = [0.0, 45.0, 0.0]\n\n[sources_HO]'))
    assert P3.ao.aoMode == 'SLAO' and model.AO_type == 'SLAO'
    model.ComputePSD()
    return P3, model


@lru_cache(maxsize=1)
def build_MCAO_models():
    ''' MAVIStest (8 LGS, 9 science pointings on a 3x3 grid) with the LGS WFS cone-effect error enabled '''
    P3, model = _tiptop_models(PERF_TEST / 'MAVIStest.ini', 9, 320, 0.16, replace=('addMcaoWFsensConeError = False', 'addMcaoWFsensConeError = True'))
    assert P3.ao.aoMode == 'MCAO' and model.AO_type == 'MCAO' and model.add_MCAO_cone
    model.ComputePSD()
    return P3, model


# ------------------------------------------------ Grids and units ------------------------------------------------
def on_P3_grid(x, model, n=None):
    ''' TipTorch half- or full-grid tensor as a NumPy map on P3's grid of n pixels (default: one pixel less), the DC stays on the same pixel '''
    x = x.detach()
    if x.shape[-1] != x.shape[-2]:
        x = model.half_PSD_to_full(x)
    x = host(x.squeeze())
    n = x.shape[-1] - 1 if n is None else n
    return x[..., :n, :n]


def operator_on_P3_grid(W, model):
    ''' TipTorch operator [1, nOtf_AO_y, nOtf_AO_x, a, b] on the half grid as a complex NumPy array [resAO, resAO, a, b] '''
    W = W[0].detach()
    full = torch.cat([W, torch.flip(W[:, :-1], dims=(0, 1))], dim=1)
    return full.cpu().numpy()[:-1, :-1]


def P3_PSD_to_nm2(P3):
    ''' P3 PSDs are rad² at wvlRef per grid pixel: nm² = PSD * (dk * rad2nm)² '''
    return ((2*host(P3.freq.kcMax_) / P3.freq.resAO) * P3.freq.wvlRef*1e9 / (2*np.pi))**2


def embed_AO(P3, x):
    ''' Place an AO-area map [resAO, resAO] on P3's full grid '''
    i1 = int(np.ceil(P3.freq.nOtf/2 - P3.freq.resAO/2))
    full = np.zeros((P3.freq.nOtf, P3.freq.nOtf), dtype=x.dtype)
    full[i1 : i1 + P3.freq.resAO, i1 : i1 + P3.freq.resAO] = x
    return full


def zero_DC(x):
    x = x.copy()
    x[..., x.shape[-2]//2, x.shape[-1]//2] = 0.0
    return x


# ------------------------------------------------ Terms ------------------------------------------------
def PSD_terms(P3, model):
    ''' The six PSD contributors of both models in rad² at the science wavelength (AO-area terms on the AO grid, fitting on the full grid) '''
    P3_terms = {
        'fitting':         P3.fittingPSD(),
        'aliasing':        P3.aliasingPSD(),
        'WFS noise':       P3.noisePSD(),
        'spatio-temporal': P3.spatioTemporalPSD(),
        'chromatism':      P3.chromatismPSD(),
        'diff. refract':   P3.differentialRefractionPSD(),
    }
    scale = (model.wvl_atm / model.wvl).item()**2 # TipTorch PSDs are rad² at the atmosphere wavelength
    P3_terms = {key: host(value).squeeze() for key, value in P3_terms.items()}
    TT_terms = {key: zero_DC(on_P3_grid(model.PSDs[key], model)) * scale for key in P3_terms}
    return P3_terms, TT_terms


def addon_terms(P3, model):
    ''' TipTorch's P3-style error terms against their P3 originals, on P3's full grid (nm², the tilt filter is dimensionless) '''
    nm2 = P3_PSD_to_nm2(P3)
    focus = host(P3.FocusFilter())
    P3_terms = {
        'tilt filter': host(P3.TiltFilter()),
        'focus error': focus / focus.sum() * FOCUS_ERROR_NM**2,
        'extra error': host(P3.extraErrorPSD()) * nm2,
        'wind shake':  embed_AO(P3, host(P3.windShakePSD())) * nm2,
    }
    # The terms are enabled on the model and read back from its PSDs dictionary (half grids in rad²/m²)
    model.extra_error_shape = (EXTRA_ERROR['exponent'], EXTRA_ERROR['k_min'], EXTRA_ERROR['k_max'])
    model.extra_error_nm = torch.full((model.N_src,), EXTRA_ERROR['rms_nm'], device=model.device, dtype=model.dtype)
    model.focus_error_nm = FOCUS_ERROR_NM
    model.vibration_PSD = model.make_tensor(np.asarray(fits.getdata(WIND_PSD_FILE), dtype=np.float64))
    for key in P3_terms:
        model.PSD_include[key] = True
    model.ComputePSD()
    norm = model._PSD_norm().item()
    TT_terms = {
        'tilt filter': on_P3_grid(model.PSDs['tilt filter'], model),
        'focus error': on_P3_grid(model.PSDs['focus error'], model) * norm,
        'extra error': on_P3_grid(model.PSDs['extra error'], model) * norm,
        'wind shake':  on_P3_grid(model.PSD_padder(model.PSDs['wind shake']), model) * norm,
    }
    return P3_terms, TT_terms


def SLAO_terms(P3, model):
    ''' Cone effect (full grid), spatio-temporal and anisoplanatism PSDs (AO grid) per source of the SLAO models, rad² at the science wavelength '''
    scale = (model.wvl_atm / model.wvl).item()**2
    n_full, n_AO = P3.freq.nOtf, P3.freq.resAO
    i1 = int(np.ceil(n_full/2 - n_AO/2))
    A = model._anisoplanatism_phasor() # TipTorch folds the anisoplanatism into the spatio-temporal PSD; P3's standalone term is 2 (1 - Re A) W_atm
    aniso_TT = 2*(model.Cn2_weights.sum(dim=-1).view(-1, 1, 1) - A.real) * model.W_atm * model.mask_corrected_AO
    P3_terms = { # TipTorch's cone effect is restricted to the AO-corrected area, P3's full-grid term is cropped and masked accordingly
        'cone effect':     host(P3.focalAnisoplanatismPSD())[i1:i1+n_AO, i1:i1+n_AO] * host(P3.freq.mskInAO_),
        'spatio-temporal': np.moveaxis(host(P3.spatioTemporalPSD()), -1, 0),
        'anisoplanatism':  np.moveaxis(host(P3.anisoplanatismPSD()), -1, 0),
    }
    TT_terms = {
        'cone effect':     on_P3_grid(model.PSDs['cone effect'], model, n_AO) * scale,
        'spatio-temporal': np.stack([on_P3_grid(model.PSDs['spatio-temporal'][s], model, n_AO) for s in range(model.N_src)]) * scale,
        'anisoplanatism':  np.stack([on_P3_grid(aniso_TT[s], model, n_AO) for s in range(model.N_src)]) * scale,
    }
    return P3_terms, TT_terms


def MCAO_cone_terms(P3, model):
    ''' PSD of the volume not sensed by the LGS WFSs [N_src, resAO, resAO] of both models, rad² at the science wavelength, from their own residual PSDs '''
    import cupy as cp
    xp = cp if hasattr(P3.freq.k2_, 'get') else np
    i1, n = int(np.ceil(P3.freq.nOtf/2 - P3.freq.resAO/2)), P3.freq.resAO
    residual = xp.zeros((P3.freq.nOtf, P3.freq.nOtf, model.N_src), dtype=P3.dtype)
    residual[i1:i1+n, i1:i1+n] = P3.noisePSD() + P3.aliasingPSD()[..., None] + P3.differentialRefractionPSD() + P3.chromatismPSD() + P3.spatioTemporalPSD()
    cone_P3 = np.moveaxis(host(P3.mcaoWFsensConePSD(residual))[i1:i1+n, i1:i1+n], -1, 0)

    PSD_AO = sum(model.PSDs[key] for key in ('WFS noise', 'aliasing', 'diff. refract', 'chromatism', 'spatio-temporal'))
    cone_TT = model.ConeEffectPSD(PSD_AO)
    scale = (model.wvl_atm / model.wvl).item()**2
    return cone_P3, np.stack([on_P3_grid(cone_TT[s], model, n) for s in range(model.N_src)]) * scale


def P3_layer_projector(P3, source=0):
    ''' P3's layer-to-direction projector P_beta_L and the temporal frequencies, as P3 builds them inside spatioTemporalPSD '''
    import cupy as cp
    nK, nL = P3.freq.resAO, P3.ao.atm.nL
    heights = P3.ao.atm.heights * P3.strechFactor
    delta_T = P3.ao.rtc.holoop['delay'] / P3.ao.rtc.holoop['rate']
    wind_x, wind_y = np.cos(np.deg2rad(P3.ao.atm.wDir)), np.sin(np.deg2rad(P3.ao.atm.wDir))
    beta_x, beta_y = P3.ao.src.direction[:, source]

    P_beta_L = cp.zeros([nK, nK, 1, nL], dtype=complex)
    freq_t = []
    for j in range(nL):
        freq_t.append(wind_x[j]*P3.freq.kxAO_ + wind_y[j]*P3.freq.kyAO_)
        phase = heights[j] * (beta_x*P3.freq.kxAO_ + beta_y*P3.freq.kyAO_) - delta_T * P3.ao.atm.wSpeed[j] * freq_t[j]
        P_beta_L[:, :, 0, j] = cp.exp(2j*cp.pi*phase)
    return host(P_beta_L), host(cp.stack(freq_t, axis=2))


def reconstructor_terms(P3, model):
    ''' Tomographic operators of both models on the AO grid for layer 0 / guide star 0: magnitudes of the reconstructors, real parts of the phasors '''
    AO_mask = model.mask_corrected_AO.unsqueeze(-1).unsqueeze(-1)
    mask_P3 = host(P3.freq.mskInAO_)
    P_beta_L_P3, freq_t_P3 = P3_layer_projector(P3)
    P3_terms = {
        'W_tomo':    np.abs(host(P3.tomographicReconstructor()))[..., 0, 0],
        'W_alpha':   np.abs(host(P3.Walpha))[..., 0, 0],
        'P_beta_DM': np.real(host(P3.PbetaDM[0]).astype(complex))[..., 0, 0] * mask_P3,
        'P_beta_L':  np.real(P_beta_L_P3)[..., 0, 0] * mask_P3,
        'freq_t':    np.abs(freq_t_P3)[..., 0],
    }
    TT_terms = {
        'W_tomo':    np.abs(operator_on_P3_grid(model.W_tomo, model))[..., 0, 0],
        'W_alpha':   np.abs(operator_on_P3_grid(model.W_alpha * AO_mask, model))[..., 0, 0],
        'P_beta_DM': np.real(operator_on_P3_grid(model.P_beta_DM * AO_mask, model))[..., 0, 0],
        'P_beta_L':  np.real(operator_on_P3_grid(model.P_beta_L * AO_mask, model))[..., 0, 0],
        'freq_t':    np.abs(operator_on_P3_grid((model.freq_t / model.wind_speed.view(1, 1, 1, -1)).unsqueeze(-1), model))[..., 0, 0],
    }
    return P3_terms, TT_terms


# ------------------------------------------------ Statistics and plots ------------------------------------------------
def difference_stats(TT, P3, title=None):
    ''' Relative difference (TipTorch - P3) / P3 in percent where P3 is significant, and the maximum absolute difference relative to P3's peak '''
    significant = np.abs(P3) > 1e-3 * np.abs(P3).max()
    relative = 100 * (TT[significant] - P3[significant]) / P3[significant]
    stats = dict(median_rel=np.median(relative), p90_rel=np.percentile(np.abs(relative), 90), max_abs_rel_peak=100*np.abs(TT - P3).max()/np.abs(P3).max())
    if title:
        print(f'{title:16s}: median {stats["median_rel"]:+6.2f} %,  |rel| 90th pct {stats["p90_rel"]:6.2f} %,  max |diff| {stats["max_abs_rel_peak"]:6.2f} % of peak')
    return stats


def radial_profile(image, dk):
    ''' Azimuthal mean about the central pixel; radii in [1/m] '''
    y, x = np.indices(image.shape)
    r = np.round(np.hypot(x - image.shape[1]//2, y - image.shape[0]//2)).astype(int).ravel()
    profile = np.bincount(r, image.ravel()) / np.bincount(r)
    return np.arange(profile.size) * dk, profile


def _finish(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f'{name}.png', dpi=110)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def plot_maps(TT, P3, title, name, log=True, crop=None):
    ''' TipTorch and P3 maps on a shared color scale plus their relative difference, optionally cropped to the central crop x crop pixels '''
    if crop is not None and crop < TT.shape[0]:
        c = TT.shape[0] // 2
        TT, P3 = TT[c - crop//2 : c + crop//2, c - crop//2 : c + crop//2], P3[c - crop//2 : c + crop//2, c - crop//2 : c + crop//2]
    positive = np.concatenate([P3[P3 > 0].ravel(), TT[TT > 0].ravel()])
    norm = LogNorm(np.percentile(positive, 10), np.percentile(positive, 99.975)) if log and positive.size else None
    difference = 100 * (TT - P3) / np.where(np.abs(P3) > 1e-3*np.abs(P3).max(), P3, np.nan)
    limit = np.nanpercentile(np.abs(difference), 97.5)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, image, label in ((axes[0], TT, 'TipTorch'), (axes[1], P3, 'P3')):
        im = ax.imshow(image, norm=norm, cmap='viridis')
        ax.set_title(f'{label} {title}')
        ax.axis('off')
    fig.colorbar(im, ax=axes[:2], fraction=0.025)
    im = axes[2].imshow(difference, cmap='RdBu_r', vmin=-limit, vmax=limit)
    axes[2].set_title('(TipTorch - P3) / P3 [%]')
    axes[2].axis('off')
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    _finish(fig, name)


def plot_radial_profiles(P3_terms, TT_terms, dk, title, name, ylabel):
    fig, ax = plt.subplots(figsize=(11, 7))
    for i, key in enumerate(P3_terms):
        for terms, label, style in ((P3_terms, 'P3', '--'), (TT_terms, 'TipTorch', '-')):
            radii, profile = radial_profile(terms[key], dk)
            ax.plot(radii, profile, style, color=f'C{i}', label=f'{label} {key}', linewidth=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(dk, None)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlabel('spatial frequency [1/m]')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    _finish(fig, name)


# ------------------------------------------------ Checks ------------------------------------------------
def test_PSD_contributors_match_P3():
    P3, model = build_models()
    P3_terms, TT_terms = PSD_terms(P3, model)
    print('PSD contributors (rad^2 at the science wavelength):')
    stats = {key: difference_stats(TT_terms[key], P3_terms[key], key) for key in PSD_TERMS}
    assert abs(stats['fitting']['median_rel']) < 1.0
    assert abs(stats['chromatism']['median_rel']) < 5.0 # air refractive index models differ slightly
    assert abs(stats['spatio-temporal']['median_rel']) < 5.0
    assert all(np.isfinite(TT_terms[key]).all() for key in PSD_TERMS)


def test_tomographic_operators_match_P3():
    P3, model = build_models()
    P3_terms, TT_terms = reconstructor_terms(P3, model)
    print('Tomographic operators (layer 0 / guide star 0):')
    stats = {key: difference_stats(TT_terms[key], P3_terms[key], key) for key in P3_terms}
    for key in ('W_alpha', 'P_beta_DM', 'P_beta_L', 'freq_t'):
        assert stats[key]['max_abs_rel_peak'] < 1.0, key
    assert stats['W_tomo']['max_abs_rel_peak'] < 10.0 # relative errors are dominated by near-zero entries, compare to the peak


def test_tilt_filter_matches_P3():
    P3, model = build_models()
    tilt_P3, tilt_TT = host(P3.TiltFilter()), addon_terms(P3, model)[1]['tilt filter']
    assert tilt_TT.shape == tilt_P3.shape
    assert tilt_TT[tilt_TT.shape[0]//2, tilt_TT.shape[1]//2] < 1e-9 # tip/tilt is fully rejected at the origin
    assert np.all((tilt_TT >= 0) & (tilt_TT <= 1))
    assert np.abs(tilt_TT - tilt_P3).max() < 1e-2 # the two grids differ by 0.2 % in frequency step


def test_focus_error_PSD_matches_P3():
    P3, model = build_models()
    P3_terms, TT_terms = addon_terms(P3, model)
    focus_P3, focus_TT = P3_terms['focus error'], TT_terms['focus error']
    np.testing.assert_allclose((model.half_PSD_to_full(model.PSDs['focus error']) * model._PSD_norm()).sum().item(), FOCUS_ERROR_NM**2, rtol=1e-5) # on TipTorch's own grid
    assert np.abs(focus_TT - focus_P3).max() < 1e-2 * focus_P3.max()


def test_extra_error_PSD_matches_P3():
    P3, model = build_models()
    P3_terms, TT_terms = addon_terms(P3, model)
    extra_P3, extra_TT = P3_terms['extra error'], TT_terms['extra error']
    np.testing.assert_allclose((model.half_PSD_to_full(model.PSDs['extra error']) * model._PSD_norm()).sum().item(), EXTRA_ERROR['rms_nm']**2, rtol=1e-5) # on TipTorch's own grid
    np.testing.assert_allclose(extra_P3.sum(), EXTRA_ERROR['rms_nm']**2, rtol=1e-6)
    assert extra_TT[extra_TT.shape[0]//2, extra_TT.shape[1]//2] == 0 # TipTorch removes the DC that P3 keeps
    assert difference_stats(zero_DC(extra_TT), zero_DC(extra_P3))['p90_rel'] < 1.0


def test_wind_shake_PSD_matches_P3():
    P3, model = build_models()
    P3_terms, TT_terms = addon_terms(P3, model)
    wind_P3, wind_TT = P3_terms['wind shake'], TT_terms['wind shake']
    assert np.isfinite(wind_TT).all() and wind_TT.min() >= 0
    np.testing.assert_allclose(wind_TT.sum(), wind_P3.sum(), rtol=1e-2) # same temporal integration of the rejection transfer function
    assert np.abs(wind_TT - wind_P3).max() < 2e-2 * wind_P3.max()


def test_SLAO_cone_effect_matches_P3():
    P3, model = build_SLAO_models()
    P3_terms, TT_terms = SLAO_terms(P3, model)
    stats = difference_stats(TT_terms['cone effect'], P3_terms['cone effect'], 'cone effect (AO area)')
    assert stats['p90_rel'] < 1.0 and stats['max_abs_rel_peak'] < 1.0
    np.testing.assert_allclose(TT_terms['cone effect'].sum(), P3_terms['cone effect'].sum(), rtol=5e-3) # analytical pupil means vs P3's 1001-point sampling
    assert model.PSDs['cone effect'].shape[-2:] == (model.nOtf_AO_y, model.nOtf_AO_x) # AO grid only (P3 also fills the ring kc < k < kc/g)


def test_SLAO_anisoplanatism_matches_P3():
    P3, model = build_SLAO_models()
    P3_terms, TT_terms = SLAO_terms(P3, model)
    print('SLAO spatio-temporal PSD with anisoplanatism (sources: on-axis, 10" diagonal, 10" along x):')
    # P3's SCAO branch pairs the x offset with ky and TipTorch with kx: the maps coincide for the diagonal source and are transposed for the x source
    for s in (0, 1):
        assert difference_stats(TT_terms['spatio-temporal'][s], P3_terms['spatio-temporal'][s], f'spatio-temporal {s}')['max_abs_rel_peak'] < 0.5
    assert difference_stats(TT_terms['anisoplanatism'][1], P3_terms['anisoplanatism'][1], 'anisoplanatism 1')['max_abs_rel_peak'] < 0.1
    assert difference_stats(TT_terms['anisoplanatism'][2].T, P3_terms['anisoplanatism'][2], 'anisoplanatism 2 (T)')['max_abs_rel_peak'] < 0.1
    assert difference_stats(TT_terms['anisoplanatism'][2], P3_terms['anisoplanatism'][2])['max_abs_rel_peak'] > 10.0
    # total HO wavefront error per source (nm RMS); P3 also counts the cone effect outside the AO area (about 18 nm here)
    HO_TT, HO_P3 = host(model.PSD.sum(dim=(-2,-1)).sqrt()).flatten(), np.sqrt(host(P3.PSD).sum(axis=(0, 1)))
    print(f'  HO residual [nm]: TipTorch {np.round(HO_TT, 1)}, P3 {np.round(HO_P3, 1)}')
    np.testing.assert_allclose(HO_TT[:2], HO_P3[:2], rtol=1.5e-2)


def test_MCAO_cone_effect_matches_P3():
    P3, model = build_MCAO_models()
    cone_P3, cone_TT = MCAO_cone_terms(P3, model)
    assert cone_TT.shape == cone_P3.shape and np.isfinite(cone_TT).all()
    assert np.abs(cone_P3[4]).max() == 0 and np.abs(cone_TT[4]).max() == 0 # the on-axis pointing is inside the sensed volume
    print('MCAO LGS WFS cone effect PSD (off-axis pointings):')
    for s in (0, 1, 3):
        stats = difference_stats(cone_TT[s], cone_P3[s], f'MCAO cone, pointing {s}')
        assert stats['max_abs_rel_peak'] < 5.0 # the residual PSDs that feed the term differ by a few percent (aliasing / noise physics)
    assert 'cone effect' in model.PSDs and model.PSDs['cone effect'].shape[0] == model.N_src


def run_all():
    for test in (test_PSD_contributors_match_P3, test_tomographic_operators_match_P3, test_tilt_filter_matches_P3,
                 test_focus_error_PSD_matches_P3, test_extra_error_PSD_matches_P3, test_wind_shake_PSD_matches_P3,
                 test_SLAO_cone_effect_matches_P3, test_SLAO_anisoplanatism_matches_P3, test_MCAO_cone_effect_matches_P3):
        test()
    print('PSD comparison with P3 passed')


#%% Checks and figures
if __name__ == '__main__':
    run_all()
    P3, model = build_models()
    dk = float(model.dk)

    #%% PSD contributors
    P3_PSDs, TT_PSDs = PSD_terms(P3, model)
    for key in PSD_TERMS:
        plot_maps(TT_PSDs[key], P3_PSDs[key], f'{key} PSD', f'PSD_{key.replace(" ", "_").replace(".", "")}')
    plot_radial_profiles(P3_PSDs, TT_PSDs, dk, 'PSD contributors', 'PSD_radial_profiles', 'PSD [rad² / (1/m)²]')

    #%% P3-style error terms of TipTorch
    P3_addons, TT_addons = addon_terms(P3, model)
    for key in P3_addons:
        plot_maps(TT_addons[key], P3_addons[key], key, f'addon_{key.replace(" ", "_")}', log=key != 'tilt filter', crop=None if key == 'tilt filter' else 3*P3.freq.resAO)
    plot_radial_profiles({k: v for k, v in P3_addons.items() if k != 'tilt filter'}, {k: v for k, v in TT_addons.items() if k != 'tilt filter'},
                         dk, 'PSD add-ons', 'addon_radial_profiles', 'PSD [nm² / pixel]')

    #%% Tomographic operators
    P3_ops, TT_ops = reconstructor_terms(P3, model)
    for key in P3_ops:
        plot_maps(TT_ops[key], P3_ops[key], key, f'operator_{key}', log=False)

    #%% SLAO: cone effect and anisoplanatism (ERIS_LGS with off-axis sources)
    P3_SLAO, model_SLAO = build_SLAO_models()
    P3_terms, TT_terms = SLAO_terms(P3_SLAO, model_SLAO)
    plot_maps(TT_terms['cone effect'], P3_terms['cone effect'], 'cone effect PSD', 'SLAO_cone_effect', crop=3*P3_SLAO.freq.resAO)
    plot_maps(TT_terms['spatio-temporal'][1], P3_terms['spatio-temporal'][1], 'spatio-temporal PSD, 10" off-axis', 'SLAO_spatio-temporal_off-axis')
    plot_maps(TT_terms['anisoplanatism'][1], P3_terms['anisoplanatism'][1], 'anisoplanatism PSD, 10" off-axis', 'SLAO_anisoplanatism')

    #%% MCAO: LGS WFS cone effect (MAVIStest)
    P3_MCAO, model_MCAO = build_MCAO_models()
    cone_P3, cone_TT = MCAO_cone_terms(P3_MCAO, model_MCAO)
    plot_maps(cone_TT[0], cone_P3[0], 'MCAO LGS WFS cone effect PSD, corner pointing', 'MCAO_cone_effect')
    print('figures written to', OUTPUT)
