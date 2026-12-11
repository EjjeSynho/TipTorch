"""
Rendering of the sparse field of a MUSEObservation in batches of sources, within a memory limit.

The PSF model simulates every source at every wavelength in one call: its memory grows with N_sources x N_wavelengths (for 111 px PSFs,
~11 MB per source and wavelength, 18-23 MB with the autograd graph of a fit), which is tens of GB for a crowded field. Here the sources
are simulated a batch at a time, the batch being as large as the memory allows, and halved if it still runs out of memory:

    BatchedField(ob, subset).render(x)              the field: without gradients, the batches are simply added up;
    BatchedField(ob, subset).loss(x, field_loss)    a loss of the field, differentiable w.r.t. x, with the exact gradient.

The gradient needs two passes, because the loss is not a sum over the sources where they overlap (it is non-linear in the sum of their
PSFs), so the losses of the batches cannot be accumulated:

    1. the field is rendered batch by batch without the graph; the loss and its gradient w.r.t. the field G = dL/dfield are computed on
       it (field-sized, cheap);
    2. every batch is rendered again with the graph and G is back-propagated through it; the results add up to dL/dx, since the field
       is the sum of the batches.

Only one batch holds a graph at a time. The result equals the one-shot gradient to the floating point precision (1e-7), at 1.3x its
time for batches of a few tens of sources and more for smaller ones: a call of the model costs ~20 ms whatever its size. When all the
sources fit in one batch, the loss is computed in one shot, as without this module.

Only BatchedField._two_passes assumes an exact gradient: an approximate one for thousands of sources (spatial tiles, active subsets)
would replace it and keep the rest.

The fluxes of the sources are solved from the data within the same limit (MUSEObservation.disentangle_flux): normal_equations
accumulates the equations of that fit over bands of the field, instead of building one image of the field per source and wavelength.
"""
import gc
import warnings

import torch

from tools.multisources import add_ROIs, extract_ROIs_from_coords

GB = 1024**3

# Peak memory of a call of the PSF model per simulated (source, wavelength), in bytes per pixel of its OTF grid (nOtf x nOtf), without
# and with the autograd graph. Measured in a sequence of batches, for 64, 111 and 161 px PSFs (nOtf = 261, 453, 657) alike: 53-56
# without the graph, 93 with the graph of an astrometry fit, 118 of a fit of all the parameters.
BYTES_PER_OTF_PIXEL = {False: 57.0, True: 120.0}
FIXED_OVERHEAD = 0.5 # memory of a model call that does not grow with its sources, in sources (measured: 0.1-0.5)
MEMORY_SAFETY  = 0.8 # fraction of the available memory given to a batch: the rest covers fragmentation and the loss
BAND_ROWS      = 32  # rows of the field per band of normal_equations: the fewer, the fewer sources reach a band (see there)

OutOfMemoryError = getattr(torch, 'OutOfMemoryError', torch.cuda.OutOfMemoryError)


def available_memory(device, memory_limit=None) -> float:
    """
    Bytes a batch may use on the device now. memory_limit [GB] caps the memory of the whole process on the device (the data and the
    model included), e.g. the VRAM of the GPU; None: what is free now (other processes may share the device).
    """
    limit = None if memory_limit is None else float(memory_limit) * GB

    if torch.device(device).type == 'cuda':
        allocated = torch.cuda.memory_allocated(device)
        available = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - allocated # cached blocks are reused
        if limit is not None:
            available = min(available, limit - allocated)
    elif limit is not None:
        available = limit
    else:
        try:
            import psutil
            available = psutil.virtual_memory().available
        except ImportError:
            available = 4 * GB # unknown

    return max(float(available), 0.0) * MEMORY_SAFETY


def sources_that_fit(ob, N_λ: int, grad: bool, reserved: float = 0.0) -> int:
    """ Sources the PSF model of the observation can simulate in one call at N_λ wavelengths, `reserved` bytes of the memory set aside """
    # A model without an OTF grid computes on the PSF stamp
    N_grid = int(getattr(getattr(ob.PSF_model, 'model', None), 'nOtf', ob.PSF_size))
    budget = available_memory(ob.device, ob.memory_limit) - reserved
    return max(int(budget / (BYTES_PER_OTF_PIXEL[grad] * N_grid**2 * N_λ) - FIXED_OVERHEAD), 0)


def plan_spectral_batches(ob, N_src: int, λ_batch_size: int, sequential: bool, reserved: float = 0.0) -> dict:
    """
    The sources and wavelength slices per call of the PSF model (the src_batch_size and λ_batch_size of PSFModelNFM.SimulateSpectralRange)
    for a full-spectrum simulation of N_src sources. The request is kept when it fits in the memory: λ_batch_size slices of one source
    (sequential) or of all the sources. Otherwise fewer sources per call, then fewer slices. reserved: bytes set aside for the simulated
    PSFs, when they stay on the device.
    """
    fit = lambda: min(1 if sequential else N_src, sources_that_fit(ob, λ_batch_size, False, reserved))
    while fit() == 0 and λ_batch_size > 2: # at least two slices: the nodes the interpolated simulation needs in a batch
        λ_batch_size = (λ_batch_size + 1) // 2
    return dict(src_batch_size=max(fit(), 1), λ_batch_size=λ_batch_size)


def normal_equations(PSFs, srcs, data, weights=None, memory_limit=None):
    """
    The normal equations of the least-squares fit of the field per wavelength,  Σ_k flux_k · PSF_k + background ≈ data:

        G = AᵀWA  [N_λ, N_src + 1, N_src + 1],    b = AᵀW·data  [N_λ, N_src + 1],    c = dataᵀW·data  [N_λ]

    The columns of A are the PSFs of the sources placed in the field, the last one is constant (the background). A itself, one image of
    the field per source and wavelength, is never built: G and b are accumulated over bands of BAND_ROWS rows of the field (fewer rows,
    then fewer wavelengths at a time, when the memory is short), each with the sources that reach it only. The χ² of any
    u = (fluxes, background) is then  uᵀGu − 2bᵀu + c.

    All in float64, whatever the precision of the PSFs: the error of the fluxes solved from G grows with the square of the condition
    number of A, 1e4 - 1e7 for a crowded field. Products in float32 gave fluxes 1e-3 off, and up to 10 % for the sources at the edge
    of a cropped fit.

    PSFs: [N_src, N_λ, h, w], placed with srcs.slices_local / slices_global; data, weights: [N_λ, H, W] (weights None = 1).
    """
    (N_src, N_λ), (H, W) = PSFs.shape[:2], data.shape[-2:]
    device, dtype = PSFs.device, torch.float64
    sqrt_w = None if weights is None else weights.sqrt()
    G = torch.zeros(N_λ, N_src + 1, N_src + 1, device=device, dtype=dtype)
    b = torch.zeros(N_λ, N_src + 1, device=device, dtype=dtype)

    # A band holds its rows of the field for every source and wavelength, at most
    row_bytes = (N_src + 1) * W * 8
    budget    = available_memory(device, memory_limit)
    N_rows    = int(budget / (row_bytes * N_λ))
    N_λ_band  = N_λ if N_rows >= 1 else max(int(budget / row_bytes), 1)
    N_rows    = min(max(N_rows, 1), BAND_ROWS, H)

    for λ0 in range(0, N_λ, N_λ_band):
        λs = slice(λ0, min(λ0 + N_λ_band, N_λ))
        for r0 in range(0, H, N_rows):
            r1      = min(r0 + N_rows, H)
            reached = [k for k, ((y0, y1), _) in enumerate(srcs.slices_global) if y0 < r1 and y1 > r0]
            columns = torch.tensor(reached + [N_src], device=device) # of A: the sources that reach the band and the background
            band    = torch.zeros(λs.stop - λs.start, len(columns), r1 - r0, W, device=device, dtype=dtype) # Aᵀ of the rows r0...r1
            band[:, -1] = 1.0
            for i, k in enumerate(reached):
                ((v0, _), (u0, u1)), ((y0, y1), (x0, x1)) = srcs.slices_local[k], srcs.slices_global[k]
                top, bottom = max(y0, r0), min(y1, r1) # rows of the PSF stamp in the band
                band[:, i, top - r0:bottom - r0, x0:x1] = PSFs[k, λs, v0 + top - y0:v0 + bottom - y0, u0:u1]

            target = data[λs, r0:r1].to(dtype)
            if sqrt_w is not None: # the rows of A and the data scaled by √W
                band  *= sqrt_w[λs, None, r0:r1]
                target = target * sqrt_w[λs, r0:r1]

            band = band.flatten(-2)
            G[λs, columns[:, None], columns] += torch.bmm(band, band.transpose(1, 2))
            b[λs, columns] += torch.bmm(band, target.reshape(len(band), -1, 1)).squeeze(-1)

    squared = data.to(dtype).pow(2)
    c = (squared if weights is None else squared * weights).sum(dim=(-2, -1))
    return G, b, c

class BatchedField:
    """
    The sparse field of the sources `subset` of a MUSEObservation, rendered in batches of sources (see the module docstring).

    subset:          SourcesSubset, None = all the sources;
    to_inputs:       x -> the inputs of the PSF model {name: tensor} for all the sources, with the graph of x. Default: x is the stacked
                     parameter vector of the model (inputs_manager.unstack);
    N_src_per_batch: sources per batch; None = as many as fit in ob.memory_limit (in what is free on the device, if it is None).
    """

    def __init__(self, ob, subset=None, to_inputs=None, N_src_per_batch=None, verbose=False):
        if N_src_per_batch is not None and N_src_per_batch < 1:
            raise ValueError(f"N_src_per_batch must be a positive integer or None, got {N_src_per_batch!r}.")
        self.ob, self.model = ob, ob.PSF_model
        self.subset    = ob.sources.select(None) if subset is None else subset
        self.to_inputs = to_inputs
        self.verbose   = verbose
        self._requested = N_src_per_batch
        self._per_batch = {} # {with the graph: sources per batch}


    # ------------------------------------------------------------------ batches
    def sources_per_batch(self, grad: bool) -> int:
        """ Sources simulated in one call of the model, with or without the graph (it roughly doubles the memory of a source) """
        if grad not in self._per_batch:
            n = int(self._requested or sources_that_fit(self.ob, self.ob.N_wvl, grad))
            if n == 0:
                raise MemoryError(f"Not enough memory to simulate one source at {self.ob.N_wvl} wavelengths: free memory on the device, "
                                  f"raise memory_limit or reduce PSF_size.")
            self._per_batch[grad] = min(n, len(self.subset))
            if self.verbose and n < len(self.subset):
                print(f"Sources simulated in batches of {n} {'with' if grad else 'without'} gradients.")
        return self._per_batch[grad]


    def _in_batches(self, grad: bool, task):
        """ task(batches of sources: slices of the subset), repeated on batches half as large after an out-of-memory error """
        while True:
            n = self.sources_per_batch(grad)
            try:
                return task([slice(i, i + n) for i in range(0, len(self.subset), n)])
            except OutOfMemoryError:
                pass # handled below: inside the handler, the exception keeps the tensors of the failed call alive
            if n == 1:
                raise MemoryError("Out of memory with one source per batch: free memory on the device or reduce PSF_size.")
            gc.collect()
            torch.cuda.empty_cache()
            self._per_batch[grad] = (n + 1) // 2
            warnings.warn(f"Out of memory: the sources are now simulated in batches of {self._per_batch[grad]} instead of {n}.")


    # ------------------------------------------------------------------ rendering
    def _inputs(self, x) -> dict:
        """
        The inputs of the PSF model for x (None: its current parameters). Its inputs manager holds them afterwards, with the graph of
        x: the penalties of a fit loss read the parameters there.
        """
        manager = self.model.inputs_manager
        if x is None:
            return manager.to_dict()
        inputs = self.to_inputs(x) if self.to_inputs is not None else manager.unstack(x, include_all=True, update=True)
        self.model.update_manager_params(inputs)
        return inputs


    def _stamps(self, inputs: dict, batch: slice = slice(None)):
        """
        The sources subset[batch] simulated in one call of the model: their stamps in the field (raw PSF x flux normalization x
        rendering spectrum) and their raw PSFs [n, N_wvl, N_pix, N_pix], and their flux normalization [n, N_wvl].
        """
        ids = list(self.subset.ids[batch])
        src_ids = None if len(ids) == self.ob.N_src else ids # None = all the sources: no indexing inside the model
        F_norm  = inputs['F_norm'] if src_ids is None else inputs['F_norm'][ids]

        PSFs = self.model(dict(inputs), src_ids=src_ids, update_params=False) # a copy: the model modifies the dictionary
        flux_normalization = F_norm.view(-1, 1) * self.model.evaluate_splines(self.model.inputs_manager['F_norm_λ_ctrl'], self.model.λ_sim_normed)
        scale = flux_normalization * self.subset.spectra_sparse[batch]
        return PSFs * scale.view(len(ids), -1, 1, 1), PSFs, flux_normalization


    def _add(self, field: torch.Tensor, stamps: torch.Tensor, batch: slice = slice(None)) -> torch.Tensor:
        """ The stamps of the sources subset[batch] added to the field at their positions """
        return add_ROIs(field, stamps, self.subset.slices_local[batch], self.subset.slices_global[batch])


    def _empty_field(self) -> torch.Tensor:
        return torch.zeros_like(self.ob.canvas_sparse)


    def _render_batches(self, x, batches: list, return_PSFs: bool):
        inputs = self._inputs(x)
        field, PSFs, flux_normalization = self._empty_field(), [], []
        for batch in batches:
            stamps, PSFs_batch, flux_normalization_batch = self._stamps(inputs, batch)
            self._add(field, stamps, batch)
            flux_normalization.append(flux_normalization_batch)
            if return_PSFs:
                PSFs.append(PSFs_batch)
        return field, (torch.cat(PSFs) if return_PSFs else None), torch.cat(flux_normalization)


    def render(self, x=None, return_PSFs: bool = False):
        """
        The field of the subset for x (None: the current parameters of the model). Returns the field [N_wvl, H, W], the raw PSFs
        [N, N_wvl, N_pix, N_pix] (None unless return_PSFs) and the flux normalization [N, N_wvl].

        Without gradients (torch.no_grad) the sources are simulated in batches. With gradients they are simulated in one call, whose
        memory grows with N_sources x N_wavelengths: the graph of the field cannot be kept batch by batch (see loss for that).
        """
        if torch.is_grad_enabled():
            stamps, PSFs, flux_normalization = self._stamps(self._inputs(x))
            return self._add(self._empty_field(), stamps), (PSFs if return_PSFs else None), flux_normalization

        return self._in_batches(False, lambda batches: self._render_batches(x, batches, return_PSFs))


    # ------------------------------------------------------------------ loss and gradient
    def _batch_gradient(self, x: torch.Tensor, batch: slice, G: torch.Tensor) -> torch.Tensor:
        """ G = dL/dfield back-propagated to x through the sources subset[batch] """
        stamps = self._stamps(self._inputs(x), batch)[0]
        # G cut into the stamps of the sources. Adding the stamps to a field and back-propagating G through it gives the same, but
        # copies the field once per source (4 % of the time of a gradient for 509 sources)
        G_stamps = extract_ROIs_from_coords(G, self.subset.slices_local[batch], self.subset.slices_global[batch], self.ob.PSF_size)
        return torch.autograd.grad(stamps, x, grad_outputs=torch.stack(G_stamps))[0]


    def _two_passes(self, x: torch.Tensor, field_loss, batches: list):
        """ (field_loss(field for x), its exact gradient w.r.t. x), detached: see the module docstring """
        x = x.detach().clone().requires_grad_(True)

        # 1. The field without the graph, the loss on it and its gradients w.r.t. the field and, directly, x (the penalties of the loss
        #    on the parameters, which it reads in the inputs manager of the model)
        with torch.no_grad():
            field = self.render(x)[0]
        field.requires_grad_(True)
        self._inputs(x)
        loss = field_loss(field)
        G, gradient = torch.autograd.grad(loss, [field, x], allow_unused=True)

        # 2. The gradient w.r.t. the field back-propagated through every batch
        gradient = torch.zeros_like(x) if gradient is None else gradient
        for batch in batches:
            gradient = gradient + self._batch_gradient(x, batch, G)

        return loss.detach(), gradient


    def loss(self, x: torch.Tensor, field_loss) -> torch.Tensor:
        """
        field_loss(field of the subset for x) -> scalar, differentiable w.r.t. x: in one shot when all the sources fit in one batch,
        otherwise the value and the exact gradient computed in batches and attached to x, so that an optimizer or a backward pass
        through whatever produced x use them as they are. Second derivatives are not available in batches.
        field_loss may also depend on x through the parameters held by the inputs manager of the PSF model (the penalties of a fit).
        """
        def task(batches):
            if len(batches) == 1 or not torch.is_grad_enabled():
                return field_loss(self.render(x)[0])
            value, gradient = self._two_passes(x, field_loss, batches)
            # Value: the loss, since (x - x.detach()) is zero; gradient w.r.t. x: the one accumulated over the batches
            return value + ((x - x.detach()) * gradient).sum()

        return self._in_batches(True, task)
