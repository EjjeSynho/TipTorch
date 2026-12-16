import numpy as np
import torch
import matplotlib.pyplot as plt
from photutils.profiles import RadialProfile
from matplotlib import cm
from tiptorch.tools.utils import safe_centroid
import warnings
from contextlib import contextmanager

try:
    from graphviz import Digraph
except:
    import warnings
    class Digraph:
        def __init__(self, *args, **kwargs):
            warnings.warn("Graphviz package is not installed. Autograd. graph visualization will not be available.")
            pass   
        def node(self, *args, **kwargs): pass
        def edge(self, *args, **kwargs): pass


def iter_graph(root, callback):
    queue = [root]
    seen = set()
    while queue:
        fn = queue.pop()
        if fn in seen:
            continue
        seen.add(fn)
        for next_fn, _ in fn.next_functions:
            if next_fn is not None:
                queue.append(next_fn)
        callback(fn)


def register_hooks(var):
    fn_dict = {}
    def hook_c_b(fn):
        def register_grad(grad_input, grad_output):
            fn_dict[fn] = grad_input
        try:
            fn.register_hook(register_grad)
        except (AttributeError, RuntimeError):
            pass  # some internal nodes (e.g. AccumulateGrad) may not support register_hook

    iter_graph(var.grad_fn, hook_c_b)

    def is_bad_grad(grad_output):
        if grad_output is None:
            return False
        return grad_output.isnan().any() or (grad_output.abs() >= 1e6).any()

    def make_dot():
        node_attr = dict(style='filled',
                        shape='box',
                        align='left',
                        fontsize='12',
                        ranksep='0.1',
                        height='0.2')
        dot = Digraph(node_attr=node_attr, graph_attr=dict(size="12,12"))

        def size_to_str(size):
            return '('+(', ').join(map(str, size))+')'

        def build_graph(fn):
            if hasattr(fn, 'variable'):  # if GradAccumulator
                u = fn.variable
                node_name = 'Variable\n ' + size_to_str(u.size())
                dot.node(str(id(u)), node_name, fillcolor='lightblue')
            else:
                def grad_ord(x):
                    mins = ""
                    maxs = ""
                    y = [buf for buf in x if buf is not None]
                    for buf in y:
                        min_buf = torch.abs(buf).min().cpu().numpy().item()
                        max_buf = torch.abs(buf).max().cpu().numpy().item()

                        if min_buf < 0.1 or min_buf > 99:
                            mins += "{:.1e}".format(min_buf) + ', '
                        else:
                            mins += str(np.round(min_buf,1)) + ', '
                        if max_buf < 0.1 or max_buf > 99:
                            maxs += "{:.1e}".format(max_buf) + ', '
                        else:
                            maxs += str(np.round(max_buf,1)) + ', '
                    return mins[:-2] + ' | ' + maxs[:-2]

                if fn not in fn_dict:
                    # Node was not hooked — backward may have been cut short (e.g. by detect_anomaly)
                    dot.node(str(id(fn)), str(type(fn).__name__) + '\n(no grad captured)', fillcolor='lightgray')
                else:
                    fillcolor = 'white'
                    if any(is_bad_grad(gi) for gi in fn_dict[fn]):
                        fillcolor = 'red'
                    dot.node(str(id(fn)), str(type(fn).__name__)+'\n'+grad_ord(fn_dict[fn]), fillcolor=fillcolor)
            for next_fn, _ in fn.next_functions:
                if next_fn is not None:
                    next_id = id(getattr(next_fn, 'variable', next_fn))
                    dot.edge(str(next_id), str(id(fn)))
        iter_graph(var.grad_fn, build_graph)
        return dot

    return make_dot

# def plot_grad_graph(model, param='r0', out_path=None):
#     """
#     Run one forward+backward pass through `model` and render the autograd
#     gradient graph.  Red nodes = NaN/Inf gradients; lightgray = hook not fired.

#     Parameters
#     ----------
#     model    : callable PSF model (e.g. ob.PSF_model)
#     param    : key in model.inputs_manager to track
#     out_path : Path/str for the output PNG (without extension); None → display inline
#     """
#     leaf = model.inputs_manager[param].detach().clone().requires_grad_(True)
#     model.inputs_manager[param] = leaf

#     try:
#         loss     = model().nansum()
#         make_dot = register_hooks(loss)   # hooks must be registered before backward
#         loss.backward()
#     finally:
#         model.inputs_manager[param] = leaf.detach()

#     if leaf.grad is None:
#         print(f"  {param} grad: None  (parameter may not be connected to the graph)")
#     else:
#         g = leaf.grad
#         print(f"  {param} grad: {g}  NaN={g.isnan().any().item()}  Inf={g.isinf().any().item()}")

#     dot = make_dot()

#     if out_path is not None:
#         try:
#             from pathlib import Path
#             Path(out_path).parent.mkdir(parents=True, exist_ok=True)
#             dot.render(str(out_path), format='png', cleanup=True)
#             print(f"  Graph saved → {out_path}.png")
#             return dot
#         except Exception as e:
#             print(f"  Render to file failed ({e}), displaying inline")

#     try:
#         display(dot)
#     except NameError:
#         print(dot.source[:3000])

#     return dot

# # Usage: # display inline (Jupyter)
# plot_grad_graph(ob.PSF_model, param='r0')

# # save to PNG
# plot_grad_graph(ob.PSF_model, param='r0', out_path=Path(__file__).parent / 'r0_grad_graph')



def wavelength_to_RGB(wavelength, gamma=0.8, show_invisible=False):
    '''
    Approximate conversion of wavelength to RGB color percieved by human eye.   
    '''  
    wavelength = wavelength * 1.0 # Ensure float
    if wavelength >= 380 and wavelength <= 440:
        attenuation = 0.3 + 0.7 * (wavelength - 380) / (440 - 380)
        R = ((-(wavelength - 440) / (440 - 380)) * attenuation) ** gamma
        G = 0.0
        B = (1.0 * attenuation) ** gamma
        
    elif wavelength >= 440 and wavelength <= 490:
        R = 0.0
        G = ((wavelength - 440) / (490 - 440)) ** gamma
        B = 1.0
        
    elif wavelength >= 490 and wavelength <= 510:
        R = 0.0
        G = 1.0
        B = (-(wavelength - 510) / (510 - 490)) ** gamma
        
    elif wavelength >= 510 and wavelength <= 580:
        R = ((wavelength - 510) / (580 - 510)) ** gamma
        G = 1.0
        B = 0.0
        
    elif wavelength >= 580 and wavelength <= 645:
        R = 1.0
        G = (-(wavelength - 645) / (645 - 580)) ** gamma
        B = 0.0
        
    elif wavelength >= 645 and wavelength <= 750:
        attenuation = 0.3 + 0.7 * (750 - wavelength) / (750 - 645)
        R = (1.0 * attenuation) ** gamma
        G = 0.0
        B = 0.0
        
    else:
        a = 0.4
        R = a
        G = a
        B = a
        
        if not show_invisible:
            R = 0.0
            G = 0.0
            B = 0.0
            
    return (R, G, B)

def render_spectral_PSF(spectral_cube, λs):
    Rs, Gs, Bs = np.zeros_like(λs), np.zeros_like(λs), np.zeros_like(λs)

    for i,λ in enumerate(λs):
        Rs[i], Gs[i], Bs[i] = wavelength_to_RGB(λ, show_invisible=True)

    for id in range(0, len(λs)):
        img = np.log10( 50+np.abs(spectral_cube) )
        img /= img.max()

        spectral_slice_R = img * Rs[None, None, id]
        spectral_slice_G = img * Gs[None, None, id]
        spectral_slice_B = img * Bs[None, None, id]

        aa = np.dstack([spectral_slice_R, spectral_slice_G, spectral_slice_B])
        aa = aa / aa.max()

        plt.imshow(aa)
        plt.axis('off')
        plt.title(f'λ = {λs[id]:.2f} nm')


def equalization_levels(values, noise_sigma: float | None = 3.0, n_levels: int = 1024) -> np.ndarray:
    '''
    The histogram-equalization mapping of an image: [2, K] array of intensities (row 0, strictly increasing) and the fraction of the
    pixels below each (row 1), from the finite values. Apply it with equalize(values, levels).

    noise_sigma: only the pixels above the noise floor, median + noise_sigma robust sigmas (MAD) of the values, are equalized and the
    floor maps to 0, so that the sky noise, most of a field, stays dark instead of taking most of the range; None equalizes all pixels.
    '''
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.array([[0.0, 1.0], [0.0, 1.0]])
    floor = None
    if noise_sigma is not None:
        median = np.median(values)
        floor  = median + noise_sigma * 1.4826 * np.median(np.abs(values - median))
        if (values > floor).sum() >= 2:
            values = values[values > floor]
        else:
            floor = None
    fractions = np.linspace(0.0, 1.0, n_levels)
    levels = np.quantile(values, fractions)
    levels, first = np.unique(levels, return_index=True) # ties (e.g. many zeros) would make the mapping ambiguous
    if levels.size == 1:
        return np.array([[levels[0], levels[0] + 1.0], [0.0, 1.0]])
    levels, fractions = levels, fractions[first]
    if floor is not None: # the floor maps to 0, the faintest pixel above it to just above 0
        levels, fractions = np.concatenate([[floor], levels]), np.concatenate([[0.0], np.maximum(fractions, 1.0 / n_levels)])
    return np.stack([levels, fractions])


def equalize(values, levels) -> np.ndarray:
    ''' values mapped to [0, 1] through the histogram-equalization levels of equalization_levels() (of this or another image) '''
    return np.interp(np.nan_to_num(np.asarray(values, dtype=np.float64)), levels[0], levels[1], left=0.0, right=1.0)


def _cube_to_RGB_array(
    image,
    wavelengths = None,
    min_val = None,
    max_val = None,
    scale = 'log',
    saturation = 1.0,
    contrast   = 1.0,
    wb_shift   = 0.0,
    mg_shift   = 0.0,
    levels     = None,
    noise_sigma = 3.0,
    absolute = True,
):
    """
    Convert a (N_λ, H, W) spectral cube to a normalised (H, W, 3) RGB array.
    With absolute=False, clip negative RGB channels to zero after summing over wavelengths.

    scale: 'log', 'linear' (between min_val and max_val) or 'equalize': the brightness (mean of the channels) is histogram-equalized and
    the colour of each pixel kept. levels: the equalization levels to apply (equalization_levels() of a reference image, e.g. the data
    when the model is shown next to it); None computes them from this image, above its noise floor (noise_sigma, see equalization_levels).

    Returns
    -------
    norm_image : ndarray (H, W, 3) - clipped and normalised to [0, 1] for imshow
    v_lo       : float             - effective lower clip value used; for scale='equalize', the equalization levels used
    v_hi       : float             - effective upper clip value used; None for scale='equalize'
    """
    image_t = image if torch.is_tensor(image) else torch.as_tensor(image)
    if image_t.ndim != 3:
        raise ValueError(f"Expected image with shape (N_waves, H, W), got {tuple(image_t.shape)}")

    if wavelengths is None:
        wavelengths = np.linspace(440, 750, image_t.shape[0])
        
    wavelengths = np.asarray(wavelengths)
    
    RGB_weights_np = np.array([wavelength_to_RGB(λ, show_invisible=True) for λ in wavelengths], dtype=np.float32).T

    use_cuda = False
    if torch.cuda.is_available():
        n_waves, h, w = image_t.shape
        elem_size = torch.finfo(torch.float32).bits // 8
        est_bytes  = (n_waves * h * w + 3 * h * w) * elem_size
        free_mem, _ = torch.cuda.mem_get_info()
        use_cuda = free_mem > est_bytes * 3

    device      = torch.device("cuda") if use_cuda else image_t.device
    image_work  = image_t.to(device=device, dtype=torch.float32, copy=False)
    RGB_weights = torch.as_tensor(RGB_weights_np, device=device, dtype=torch.float32)
    channels = torch.einsum("cn,nhw->chw", RGB_weights, image_work)
    channels = channels.abs() if absolute else channels.clamp_min(0)
    image_RGB = channels.permute(1,2,0).detach().cpu().numpy() / len(wavelengths)
    
    if use_cuda:
        torch.cuda.empty_cache()

    if wb_shift != 0.0 or mg_shift != 0.0:
        wb_gains = np.array(
            [(1.0 + wb_shift) * (1.0 + mg_shift),
              1.0             * (1.0 - mg_shift),
             (1.0 - wb_shift) * (1.0 + mg_shift)],
            dtype=np.float32
        )
        image_RGB = image_RGB * wb_gains

    if scale == 'equalize':
        brightness = image_RGB.mean(axis=-1)
        if levels is None:
            levels = equalization_levels(brightness, noise_sigma)
        value  = equalize(brightness, levels)                             # [H, W] in [0, 1]
        chroma = image_RGB / np.maximum(brightness, 1e-12)[..., None]     # the colour, mean 1 over the channels
        if saturation != 1.0:
            chroma = np.maximum(1.0 + saturation * (chroma - 1.0), 0.0)
        if contrast != 1.0:
            value = np.clip(0.5 + (value - 0.5) * contrast, 0.0, 1.0)
        return np.clip(value[..., None] * chroma, 0.0, 1.0), levels, None

    if min_val is None:  min_val = 1.0
    if max_val is None:
        max_val = image_RGB.mean(axis=-1).max() * 0.85
        if max_val <= min_val:
            max_val = min_val + 1.0

    if scale == 'log':
        lo, hi       = np.log10(min_val), np.log10(max_val)
        image_scaled = np.log10(image_RGB + 1e-10)
    else:
        lo, hi       = min_val, max_val
        image_scaled = image_RGB

    if saturation != 1.0:
        # Everything below the display floor is equally dark. Otherwise a channel that is ~0 (-10 in log scale) drags the luma of
        # its pixel far down and the saturation boost lifts the other, faint channels up to full brightness (false bright dots)
        image_scaled = np.maximum(image_scaled, lo)
        luma = (0.2126 * image_scaled[..., 0]
              + 0.7152 * image_scaled[..., 1]
              + 0.0722 * image_scaled[..., 2])[..., np.newaxis]
        image_scaled = luma + saturation * (image_scaled - luma)

    if contrast != 1.0:
        mid       = (lo + hi) * 0.5
        half_span = (hi - lo) * 0.5 / contrast
        lo, hi    = mid - half_span, mid + half_span

    norm_image = (np.clip(image_scaled, lo, hi) - lo) / (hi - lo)
    return norm_image, min_val, max_val


# def PlotSpetralCubeInRGB(
#     image,
#     wavelengths = None,
#     min_val = 1e-6,
#     max_val = None,
#     scale = 'log',
#     title = None,
#     show  = True,
#     saturation = 1.0,
#     contrast = 1.0,
#     wb_shift = 0.0,
#     mg_shift = 0.0,
#     fig_size = (6, 6)
# ):
#     """
#     Map a multi-wavelength image into RGB.

#     Parameters
#     ----------
#     image : array-like, shape (N_waves, H, W) or torch.Tensor
#         Stacked wavelength slices.
#     wavelengths : sequence of length N_waves
#         Physical wavelengths corresponding to each image slice.
#     min_val : float
#         Minimum intensity for clipping. Default suits log scale (1e-6).
#         For linear scale, use 0.0.
#     max_val : float or None
#         Maximum intensity for clipping. If None, automatically computed from the
#         image histogram (99th percentile in log domain). For linear scale with
#         explicit value, use 1.0.
#     scale : {'log', 'linear'}
#         Normalisation strategy. 'log' applies log10 before clipping (default).
#     title : str, optional
#         Plot title.
#     show : bool
#         Whether to call plt.show() or not.
#     saturation : float
#         Saturation multiplier. 1.0 = original, >1 more vivid, <1 desaturated,
#         0.0 = grayscale. Default 1.0.
#     contrast : float
#         Contrast multiplier applied around the mid-point (0.5). 1.0 = original,
#         >1 higher contrast, <1 lower contrast. Default 1.0.
#     wb_shift : float
#         Red/blue white-balance shift in [-1, 1]. 0.0 = neutral. Positive values
#         boost red and suppress blue (warmer); negative values do the opposite
#         (cooler). Default 0.0.
#     mg_shift : float
#         Magenta/green white-balance shift in [-1, 1]. 0.0 = neutral. Positive
#         values boost red+blue (magenta tint) and suppress green; negative values
#         do the opposite (green tint). Default 0.0.

#     Returns
#     -------
#     image_RGB : ndarray, shape (H, W, 3)
#         The raw (pre-normalisation) RGB array.
#     """
#     norm_image, image_RGB, max_val = _cube_to_RGB_array(
#         image, wavelengths, min_val, max_val, scale,
#         saturation, contrast, wb_shift, mg_shift
#     )
#     plt.figure(figsize=fig_size, dpi=300)
#     plt.imshow(norm_image, origin="lower")
#     if title:
#         plt.title(title)
#     plt.axis('off')
#     if show:
#         plt.show()
#     return image_RGB, max_val


def save_GIF(array, duration=1e3, scale=1, path='test.gif', colormap=cm.viridis):
    from PIL import Image
    from skimage.transform import rescale
    
    gif_anim = []
    for layer in np.rollaxis(array, 2):
        buf = layer/layer.max()
        if scale != 1.0:
            buf = rescale(buf, scale, order=0)
        gif_anim.append( Image.fromarray(np.uint8(colormap(buf)*255)) )
    gif_anim[0].save(path, save_all=True, append_images=gif_anim[1:], optimize=True, duration=duration, loop=0)


def save_GIF_RGB(images_stack, duration=1e3, downscale=4, path='test.gif'):
    from PIL import Image
    from PIL.Image import Resampling
    
    gif_anim = []
    
    def remove_transparency(img, bg_colour=(255, 255, 255)):
        alpha = img.convert('RGBA').split()[-1]
        bg = Image.new("RGBA", img.size, bg_colour + (255,))
        bg.paste(img, mask=alpha)
        return bg
    
    for layer in images_stack:
        im = Image.fromarray(np.uint8(layer*255))
        im.thumbnail((im.size[0]//downscale, im.size[1]//downscale), resample=Resampling.BICUBIC)
        gif_anim.append( remove_transparency(im) )
        gif_anim[0].save(path, save_all=True, append_images=gif_anim[1:], optimize=True, duration=duration, loop=0)



def render_profile(profile, color, label, linestyle='-', linewidth=1, func=lambda x: x, ax=None, weights=None):
    x = np.arange(0, profile.shape[-1])
    
    # Central line: weighted average when weights provided, else median
    if weights is not None:
        profile_m = np.average(profile, axis=0, weights=np.asarray(weights).flatten())
    else:
        profile_m = np.median(profile, axis=0)
    
    # Uncertainty bands always anchored to the unweighted median so they remain
    # centered on the data distribution regardless of weight skew.
    profile_band = np.median(profile, axis=0)
    
    p_cutoff = 68.2/2
    n_quantiles = 1
    percentiles = np.linspace(p_cutoff/2, 100-p_cutoff, n_quantiles)
    
    alpha_func = lambda x: 0.21436045 * np.exp(-0.11711102 * x)

    for p in percentiles:
        upper_bound = np.percentile(profile - profile_band, 100-p, axis=0)
        lower_bound = np.percentile(profile - profile_band, p,  axis=0)
        if ax is not None:
            ax.fill_between(x, func(profile_band)+lower_bound, func(profile_band)+upper_bound, alpha=alpha_func(n_quantiles), color=color)
        else:
            plt.plot(x, func(profile_band)+lower_bound, color=color, linestyle='--', alpha=alpha_func(n_quantiles))
    
    if not ax is None:
        ax.plot(x, func(profile_m), color=color, label=label, linestyle=linestyle, linewidth=linewidth)
    else:
        plt.plot(x, func(profile_m), color=color, label=label, linestyle=linestyle, linewidth=linewidth)


@contextmanager
def _suppress_photutils():
    """Silence known benign photutils/astropy warnings."""
    with warnings.catch_warnings():
        for pat in [
            '.*non-finite.*',
            '.*maximum value is at the edge.*',
            '.*quadratic polynomial maximum.*',
            '.*quadratic fit does not have a maximum.*',
        ]:
            warnings.filterwarnings('ignore', message=pat)
        yield


def calc_profile(data, xycen=None):
    with _suppress_photutils():
        xycen = safe_centroid(data) if xycen is None else xycen
        edge_radii = np.arange(data.shape[-1]//2)
        rp = RadialProfile(data, xycen, edge_radii)
    return rp.profile

    
def plot_radial_PSF_profiles(
    PSF_0,
    PSF_1,
    label_0 = 'PSF(s) #1',
    label_1 = 'PSF(s) #2',
    title   = '',
    scale   = 'log',
    colors  = ['tab:blue', 'tab:orange', 'tab:green'],
    cutoff  = 20,
    centers = None,
    weights = None,
    ax = None,
    y_min = 1e-2,
    y_max = None,
    linthresh = 5e-1,
    return_profiles = False,
    suppress_plot = False
):
    """
    Plot radial profiles of two PSF sets with optional per-PSF weights.
    
    Parameters
    ----------
    PSF_0, PSF_1 : array-like
        PSF arrays with shape (N_PSFs, H, W) or (H, W)
    weights : array-like, optional
        Per-PSF weights for computing weighted average profiles. 
        Shape (N_PSFs,). If None, uses unweighted median.
    """
    if isinstance(PSF_0, torch.Tensor): PSF_0 = PSF_0.detach().cpu().numpy()
    if isinstance(PSF_1, torch.Tensor): PSF_1 = PSF_1.detach().cpu().numpy()
    
    if PSF_0.ndim == 2: PSF_0 = PSF_0[np.newaxis, ...]
    if PSF_1.ndim == 2: PSF_1 = PSF_1[np.newaxis, ...]

    N_PSFs = PSF_0.shape[0]
    assert PSF_1.shape[0] == N_PSFs, "Number of PSFs in both sets must be the same!"
    
    if weights is not None:
        weights = np.asarray(weights)
        assert weights.shape[0] == N_PSFs, f"weights must have shape ({N_PSFs},), got {weights.shape}"

    listify_PSF = lambda PSF_stack: [ x.squeeze() for x in np.split(PSF_stack, PSF_stack.shape[0], axis=0) ]
    
    # Helper to compute profiles and track valid (non-NaN) PSFs for each set
    def _radial_profiles(PSFs, centers=None):
        PSFs = listify_PSF(PSFs)

        valid = [
            (i, PSF, center) for i, (PSF, center) in enumerate(zip(PSFs, centers))
            if not np.all(np.isnan(PSF))
        ]
        valid_indices = [i for i, _, _ in valid]
        profiles = np.vstack([calc_profile(PSF, center) for _, PSF, center in valid])
        return profiles, valid_indices

    # Filter weights to match the valid (non-NaN) PSF subset for each profile set
    def _filter_weights(w, valid_idx):
        if w is None:
            return None
        w_filt = w[valid_idx]
        total = w_filt.sum()
        return w_filt / total if total > 0 else w_filt


    if centers is None:
        centers = []
        # Compute PSF peaks if not provided explicitly
        for i in range(PSF_0.shape[0]):
            with _suppress_photutils():
                centers.append(safe_centroid(PSF_0[i,...]))
    else:
        # Shared center coordinate provided for all PSFs
        if len(centers) == 2:
            centers = [centers] * N_PSFs
        # Make sure it's a list of centers
        else:
            centers = [centers[i,...] for i in range(N_PSFs)]

    profiles_0,   valid_idx_0   = _radial_profiles( PSF_0,       centers )
    profiles_1,   valid_idx_1   = _radial_profiles( PSF_1,       centers )
    profiles_err, valid_idx_err = _radial_profiles( PSF_0-PSF_1, centers )

    w_0   = _filter_weights(weights, valid_idx_0)
    w_1   = _filter_weights(weights, valid_idx_1)
    w_err = _filter_weights(weights, valid_idx_err)

    if not suppress_plot:
        if ax is None:
            fig = plt.figure(figsize=(6, 4), dpi=300)
            ax  = fig.gca()
    
    # Always normalise by a data-derived peak so that error percentages are
    # independent of the externally-supplied y_max display limit.
    if w_0 is not None:
        norm_factor = np.average(profiles_0, axis=0, weights=w_0).max()
    else:
        norm_factor = np.median(profiles_0, axis=0).max()
    if norm_factor == 0:
        norm_factor = 1.0

    p_0 = profiles_0 / norm_factor * 100.0 # [%]
    p_1 = profiles_1 / norm_factor * 100.0 # -//-
    p_err = np.abs(profiles_err / norm_factor * 100.0) # -//-

    if not suppress_plot:
        render_profile(p_0,   color=colors[0], label=label_0, linewidth=2,    ax=ax, weights=w_0)
        render_profile(p_1,   color=colors[1], label=label_1, linewidth=2,    ax=ax, weights=w_1)
        render_profile(p_err, color=colors[2], label='Error', linestyle='--', ax=ax, weights=w_err)

        # Compute max_err using weights if provided
        if w_err is not None:
            max_err = np.average(p_err, axis=0, weights=w_err).max()
        else:
            max_err = np.median(p_err, axis=0).max()
        ax.axhline(max_err, color='green', linestyle='-', alpha=0.5)

        # y_max controls the axis display limit in % units; default to the data range
        if y_max is None:
            y_max_disp = max(np.median(p_0, axis=0).max(), np.median(p_1, axis=0).max())
        else:
            y_max_disp = y_max

        if scale == 'log':
            x_max = cutoff
            ax.set_yscale('symlog', linthresh=linthresh)
            ax.set_ylim(y_min, y_max_disp)
        else:
            x_max = cutoff
            ax.set_ylim(0, y_max_disp)

        ax.set_title(title)
        ax.legend()
        ax.set_xlim(0, x_max)
        text_x = min(6, x_max * 0.15)  # keep label inside the axes
        ax.text(text_x, max_err+0.5, "Max. err.: {:.1f}%".format(max_err), fontsize=12)
        ax.set_xlabel('Pixels from on-axis, [pix]')
        ax.set_ylabel('Normalized intensity, [%]')
        ax.grid()

    if return_profiles:
        return p_0, p_1, p_err, centers
    

def plot_radial_PSF_profiles_relative(PSF_0,
                                  PSF_1,
                                #   label_0 = 'PSFs #1',
                                #   label_1 = 'PSFs #2',
                                  title   = '',
                                  scale   = 'log',
                                  colors  = ['tab:blue', 'tab:orange', 'tab:green'],
                                  cutoff  = 20,
                                  centers = None,
                                  return_profiles = False,
                                  ax = None,
                                  linthresh = 5e-1,
                                  y_min = 1e-2,
                                  suppress_plot = False):
    
    def _radial_profiles(PSFs, centers=None):
        listify_PSF = lambda PSF_stack: [ x.squeeze() for x in np.split(PSF_stack, PSF_stack.shape[0], axis=0) ]
        PSFs = listify_PSF(PSFs)
        if centers is None:
            centers = [None]*len(PSFs)
        else:
            if type(centers) is not list:
                if centers.size == 2: 
                    centers = [centers] * len(PSFs)
                else:
                    centers = [centers[i,...] for i in range(len(PSFs))]

        profiles = np.vstack( [calc_profile(PSF, center) for PSF, center in zip(PSFs, centers) if not np.all(np.isnan(PSF))] )
        return profiles

    if PSF_0.ndim == 2:
        PSF_0 = PSF_0[np.newaxis, ...]
    
    if PSF_1.ndim == 2:
        PSF_1 = PSF_1[np.newaxis, ...]
    
    if centers is None:
        centers = safe_centroid(np.nanmean(PSF_0, axis=0))
        
    # profis_0   = _radial_profiles( PSF_0, centers )
    # profis_1   = _radial_profiles( PSF_1, centers )
    profis_err = _radial_profiles( PSF_1/PSF_0, centers )
    
    # center_0 = safe_centroid(np.abs(np.nanmean(PSF_0, axis=0)))
    # center_1 = safe_centroid(np.abs(np.nanmean(PSF_1, axis=0)))
    # center_  = np.mean([center_0, center_1], axis=0)
    
    # profis_0 = _radial_profiles( PSF_0, centers )
    # profis_1 = _radial_profiles( PSF_1, centers )
    # profis_err = _radial_profiles( PSF_0 - PSF_1, center_ )

    if not suppress_plot:
        if ax is None:
            fig = plt.figure(figsize=(6, 4), dpi=300)
            ax  = fig.gca()
    
    # y_max = np.median(profis_0, axis=0).max()

    # p_0 = profis_0 / y_max * 100.0
    # p_1 = profis_1 / y_max * 100.0
    p_err = np.abs(profis_err) * 100# / y_max * 100.0)

    if not suppress_plot:
        # render_profile(p_0,   color=colors[0], label=label_0, linewidth=2, ax=ax)
        # render_profile(p_1,   color=colors[1], label=label_1, linewidth=2, ax=ax)
        render_profile(p_err, color=colors[2], label='Error', linestyle='--', ax=ax)

        max_err = np.median(p_err, axis=0).max()
        ax.axhline(max_err, color='green', linestyle='-', alpha=0.5)

        y_lim = p_err.max()
        if scale == 'log':
            x_max = cutoff
            ax.set_yscale('symlog', linthresh=linthresh)
            ax.set_ylim(y_min, y_lim)
        else:
            x_max = cutoff
            ax.set_ylim(0, y_lim)

        ax.set_title(title)
        ax.legend()
        ax.set_xlim(0, x_max)
        ax.text(x_max-16, max_err+2.5, "Max. err.: {:.1f}%".format(max_err), fontsize=12)
        ax.set_xlabel('Pixels from on-axis, [pix]')
        ax.set_ylabel('Normalized intensity, [%]')
        ax.grid()

    if return_profiles:
        return p_err


def draw_PSF_stack(
    PSF_in, PSF_out,
    average=False,
    scale='log',
    min_val=1e-16, max_val=1e16,
    crop=None,
    ax=None,
    cmap=cm.viridis
):
    
    from matplotlib.colors import LogNorm
    
    if PSF_in.ndim  == 2: PSF_in = PSF_in [None, None, ...]
    if PSF_out.ndim == 2: PSF_out = PSF_out[None, None, ...]
    
    if PSF_in.ndim  == 3: PSF_in = PSF_in [None, ...]
    if PSF_out.ndim == 3: PSF_out = PSF_out[None, ...]
    
    if isinstance(PSF_in,  np.ndarray): PSF_in  = torch.tensor(PSF_in)
    if isinstance(PSF_out, np.ndarray): PSF_out = torch.tensor(PSF_out)
    
    if crop is not None:
        if PSF_in.shape[-2] < crop or PSF_in.shape[-1] < crop:
            raise ValueError('Crop size is larger than the PSF size!')
        ROI_x = slice(PSF_in.shape[-2]//2-crop//2, PSF_in.shape[-2]//2+crop//2)
        ROI_y = slice(PSF_in.shape[-1]//2-crop//2, PSF_in.shape[-1]//2+crop//2)
    else:
        ROI_x, ROI_y = slice(None), slice(None)
    

    dPSF = (PSF_out - PSF_in).abs()
    cut = lambda x: x.abs().detach().cpu().numpy()[..., ROI_x, ROI_y] if crop is not None else x.abs().detach().cpu().numpy()
    
    if average:
        row = []
        if ax is None:
            fig = plt.figure(figsize=(6, 4), dpi=300)
            ax  = fig.gca()
            
        for wvl in range(PSF_in.shape[1]):
            row.append(
                np.hstack([cut(PSF_in[:, wvl,...].mean(dim=0)),
                           cut(PSF_out[:, wvl,...].mean(dim=0)),
                           cut(dPSF[:, wvl,...].mean(dim=0))]) )
        row  = np.vstack(row)
        if scale == 'log':
            norm = LogNorm(vmin=np.maximum(row.min(), min_val), vmax=np.minimum(row.max(), max_val))
        else:
            norm = None
        
        ax.imshow(row, norm=norm, cmap=cmap)
        # ax.set_title('Sources average')
        ax.axis('off')
        # plt.show()

    else:
        for src in range(PSF_in.shape[0]):
            if ax is None:
                fig = plt.figure(figsize=(6, 4), dpi=300)
                ax  = fig.gca()
            
            row = []
            for wvl in range(PSF_in.shape[1]):
                row.append( np.hstack([cut(PSF_in[src, wvl,...]), cut(PSF_out[src, wvl,...]), cut(dPSF[src, wvl,...])]) )
            row  = np.vstack(row)
            
            if scale == 'log':
                norm = LogNorm(vmin=np.maximum(row.min(), min_val), vmax=np.minimum(row.max(), max_val))
            else:
                norm = None
                
            ax.imshow(row, norm=norm)
            # ax.set_title('Source %d' % src)
            ax.axis('off')
            # plt.show()


def plot_chromatic_PSF_slice(
    PSF,
    wavelengths,
    norms = None,
    window_size = 50,
    scale = 'log',
    slices = ['vertical', 'horizontal', 'diagonal_1', 'diagonal_2'],
    figsize = (12, 5)
):
    """
    Plot PSF cross-sections and optionally normalization values across wavelengths.
    
    Parameters:
    -----------
    PSF : torch.Tensor
        PSF data with shape (batch, wavelength, height, width)
    wavelengths : torch.Tensor
        Wavelength values
    norms : torch.Tensor, optional
        Normalization values for each wavelength. If None, only PSF plot is shown.
    window_size : int
        Size of the window to extract from center (default: 50)
    slices : list of str
        List of slice directions to extract from the PSF (default: ['vertical', 'horizontal', 'diagonal_1', 'diagonal_2'])
    figsize : tuple
        Figure size (default: (12, 5))
    """
    if norms is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(figsize[0]//2, figsize[1]))
    
    N_wvl = PSF.shape[1]
    center_y, center_x = PSF.shape[-2] // 2, PSF.shape[-1] // 2
    half_window = window_size // 2
    
    # Calculate slice bounds
    y_start = max(0, center_y - half_window)
    y_end = min(PSF.shape[-2], center_y + half_window)
    x_start = max(0, center_x - half_window)
    x_end = min(PSF.shape[-1], center_x + half_window)
    
    wvl_colors = [wavelength_to_RGB(l, gamma=1.0) for l in np.linspace(440, 750, N_wvl)]

    for i in range(N_wvl):
        # Extract cross-sections through center and average them
        h_slice = PSF[0, i, center_y, x_start:x_end].cpu().numpy()
        v_slice = PSF[0, i, y_start:y_end, center_x].cpu().numpy()
            
        min_len = min(len(h_slice), len(v_slice))
        
        # Extract diagonal slices more efficiently
        psf_slice = PSF[0, i, y_start:y_end, x_start:x_end].cpu().numpy()
        d_slice = np.diag(psf_slice)[:min_len]
        d_slice_orth = np.diag(np.fliplr(psf_slice))[:min_len]
        
        # Make slices the same length and average
        # Create a dictionary to store all slices
        slice_dict = {
            'horizontal': h_slice[:min_len],
            'vertical':   v_slice[:min_len], 
            'diagonal_1': d_slice[:min_len],
            'diagonal_2': d_slice_orth[:min_len]
        }
        
        # Select only the requested slices and average them
        selected_slices = [slice_dict[s] for s in slices if s in slice_dict]
        slice_ = np.mean(selected_slices, axis=0)
        
        ax1.plot(slice_, color=wvl_colors[i], alpha=0.5, label=f"{wavelengths[i].item()*1e9:.0f} nm")

    if scale == 'log':
        ax1.set_yscale('symlog', linthresh=5e-4)
    elif scale == 'linear':
        ax1.set_yscale('linear')

    ax1.grid(True, which='both', alpha=0.3)
    ax1.set_xlim([0, len(slice_)-1])
    ax1.set_xlabel('')
    ax1.tick_params(axis='x', labelbottom=False)
    ax1.legend(ncol=1, fontsize='small', loc='upper right')

    if norms is not None:
        ax2.plot(wavelengths.squeeze().cpu().numpy()*1e9, norms.squeeze().cpu().numpy())
        ax2.set_xlabel('Wavelength (nm)')
        ax2.set_ylabel('Normalization')
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def hist_thresholded(
    datasets,
    threshold,
    bins=10,
    title="Multiple Histograms with Threshold (Side-by-Side)",
    xlabel="Values",
    ylabel="Percentage",
    labels=None,
    colors=None,
    alpha=0.6
):
    """
    Draws multiple normalized histograms (percentages) for the given datasets,
    grouping values above a threshold into single bars for each dataset.
    Each dataset's bars are placed side-by-side rather than overlaid.

    Parameters:
        datasets (list of array-like): A list of datasets (each dataset is a list 
                                       or array of numeric values).
        threshold (float): The threshold value.
        bins (int): Number of bins for the histograms (default: 10).
        title (str): Title of the plot (default: "Multiple Histograms with Threshold (Side-by-Side)").
        xlabel (str): Label for the x-axis (default: "Values").
        ylabel (str): Label for the y-axis (default: "Percentage").
        labels (list of str): Labels for the datasets (default: None).
        colors (list of str): List of colors for each dataset (default: None).
        alpha (float): Opacity for bars (default: 0.6).
    """
    n_datasets = len(datasets)

    # If labels are not provided, create generic labels
    if labels is None:
        labels = [f"Dataset {i+1}" for i in range(n_datasets)]

    # If colors are not provided, pick a colormap or define a simple color cycle
    if colors is None:
        cmap = plt.cm.get_cmap("tab10")
        colors = [cmap(i) for i in range(n_datasets)]

    # Combine all values below threshold to get consistent bin edges
    all_below_threshold = np.concatenate(
        [np.array(d)[np.array(d) <= threshold] for d in datasets]
    )
    # Calculate reference bin_edges for the histogram
    _, bin_edges = np.histogram(all_below_threshold, bins=bins, range=(0, threshold))

    # The total width of one bin
    total_bin_width = bin_edges[1] - bin_edges[0]
    # We'll split this bin width among the datasets
    bar_width = total_bin_width / n_datasets

    plt.figure(figsize=(8, 6))

    for i, data in enumerate(datasets):
        data_array = np.array(data)

        # Split into below / above threshold
        below_thresh = data_array[data_array <= threshold]
        above_thresh = data_array[data_array > threshold]

        # Compute histogram for the below-threshold portion
        counts, _ = np.histogram(below_thresh, bins=bin_edges)
        total_count = len(data_array)
        normalized_counts = (counts / total_count) * 100

        # Offset for this dataset so bars sit side-by-side
        offset = i * bar_width

        # Plot the side-by-side bars for below-threshold data
        plt.bar(
            bin_edges[:-1] + offset,  # shift the bin edges by offset
            normalized_counts,
            width=bar_width,
            alpha=alpha,
            color=colors[i],
            edgecolor="black",
            label=labels[i] if len(above_thresh) == 0 else None,  # avoid double-labeling
            zorder=3
        )

        # Plot a single bar for values above threshold (outliers), if any
        if len(above_thresh) > 0:
            outlier_percentage = (len(above_thresh) / total_count) * 100
            # Position the outlier bar near threshold plus the offset
            plt.bar(
                threshold + offset,
                outlier_percentage,
                width=bar_width,
                alpha=alpha,
                color=colors[i],
                edgecolor="black",
                label=f"{labels[i]} (> {threshold})",
                zorder=3
            )

    # Add grid below the plot
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7, zorder=1)

    # Adjust x limits to show the last bar properly
    plt.xlim(0, threshold + total_bin_width)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    # plt.show()


def plot_radial_PSD_profiles(PSF_model, xscale='symlog', yscale='symlog'):
    plt.figure(figsize=(6,4))
    for entry in PSF_model.PSD_include:
        PSD = PSF_model.PSDs[entry]

        if len(PSD.shape) > 1:            
            PSD_norm = (PSF_model.dk*PSF_model.wvl_atm*1e9/2/torch.pi)**2
            PSD = PSF_model.half_PSD_to_full(PSD * PSD_norm) # [nm^2]

            img = PSD[0,0,...].detach().cpu().numpy().real
            xycen = (img.shape[-1]//2, img.shape[-2]//2)  # (x, y) position tuple
            edge_radii = np.arange(img.shape[-1]//2)
            rp = RadialProfile(img, xycen, edge_radii)

            spatial_freq = rp.radius * PSF_model.dk.cpu().numpy()
            plt.plot(spatial_freq, rp.profile, label=entry, linewidth=1)

    img = PSF_model.PSD[0,0,...].detach().cpu().numpy().real
    xycen = (img.shape[-1]//2, img.shape[-2]//2)  # (x, y) position tuple
    edge_radii = np.arange(img.shape[-1]//2)
    rp = RadialProfile(img, xycen, edge_radii)
    spatial_freq = rp.radius * PSF_model.dk.cpu().numpy()
    plt.plot(spatial_freq, rp.profile, color='k', linewidth=1, linestyle='--', label='Total PSD')

    plt.ylabel(rf'PSD [nm$^2$/(1/m)$^2$]')
    
    if yscale == 'symlog' or yscale == 'log':
        plt.yscale('symlog', linthresh=1e-4)
    elif yscale == 'linear':
        plt.yscale('linear')

    if xscale == 'symlog' or xscale == 'log':
        plt.xscale('symlog', linthresh=5e-2)
    elif xscale == 'linear':
        plt.xscale('linear')

    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.xlabel('Spatial frequency (1/m)')
