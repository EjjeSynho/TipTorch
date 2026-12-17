"""Check staged backgrounds and DisplayField overlays. CPU only, no observation files needed."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch

from _common import check, finish
from tools.observations import MUSEObservation


class SyntheticObservation(MUSEObservation):
    def _load_data(self):
        self.verbose = False
        self.model_config = {'sensor_science': {}}
        self.λ_sparse = np.array([500., 700.])
        self.λ_full = np.array([500., 600., 700.])
        self.N_wvl, self.N_wvl_full = 2, 3
        self.valid_mask = torch.ones(1, 96, 96)
        self.cube_sparse = torch.tensor([2., 6.])[:, None, None].expand(-1, 96, 96).clone()
        self.cube_sparse[:, 48, 48] += 12
        self.cube_sparse[:, 47, 47] -= 8
        self.cube_full = torch.full((3, 96, 96), 15.)


def check_background():
    ob = SyntheticObservation(device='cpu')
    ob.sources_table = pd.DataFrame({'x_peak': [48], 'y_peak': [48]})
    check('Automatic sparse floor and initial full-spectrum estimate',
          ob.GetBackground().flatten().tolist() == [2., 6.] and ob.background_full.tolist() == [2., 4., 6.])

    def field(**kwargs):
        ob.DisplayField(show_markers=False, **kwargs)
        image = plt.gca().images[0]
        plt.close(image.figure)
        return image

    data = field(cmap='gray')
    check('Floor is subtracted once and negative values stay dark',
          data.get_array().max() == 12 and data.get_array().min() == 0 and data.norm(0) == 0)
    rgb = field().get_array()
    check('RGB clips negative intensities', rgb.max() > 0 and np.count_nonzero(rgb.max(axis=-1)) == 1)
    ob._ensure_model = lambda: None
    ob.simulated_sparse = torch.zeros_like(ob.cube_sparse)
    ob.DisplaySimulation(cmap='gray', plot_profiles=False)
    observed, _, residual = [ax.images[0].get_array() for ax in plt.gcf().axes]
    check('Data matches DisplayField and negative residuals retain their magnitude',
          np.array_equal(observed, data.get_array()) and residual[observed == 0].max() == 8)
    plt.close()
    ob.background_floor = 1.
    check('Changing the floor updates the display scale', field(cmap='gray').norm.vmax != data.norm.vmax)

    # Supply known solver outputs so that no PSF model or telescope data is required.
    ob.background_sparse = torch.tensor([1., 3.])
    ob._background_nodes['sparse'] = torch.arange(8.).reshape(2, 2, 2)
    ob._disentangled['sparse'] = True
    ob._refresh_background()
    check('Sparse solution interpolates both level and map until the full solve',
          torch.allclose(ob.GetBackground('full', [1])[0], ob.GetBackground().mean(dim=0)))
    sparse = field(cmap='gray').get_array()
    ob.background_full = torch.tensor([10., 11., 12.])
    ob._background_nodes['full'] = None
    ob._disentangled['full'] = True
    ob._refresh_background()
    check('Full solution takes precedence and the sparse result stays available',
          np.all(field(cmap='gray').get_array() == 4) and
          np.array_equal(field(cmap='gray', full_spectrum=False).get_array(), sparse))
    ob._reset_simulation_products()
    check('Reset restores the custom floor and removes both maps',
          ob.GetBackground().shape == (2, 1, 1) and torch.all(ob.GetBackground('full') == 1))


def check_pdf():
    ob = SyntheticObservation(device='cpu')
    ob.sources_table = pd.DataFrame({'x_peak': [48], 'y_peak': [48]})
    ob._ensure_model = lambda: None
    ob.sources = SimpleNamespace(table=ob.sources_table.reset_index())
    ob.simulated_sparse = (ob.cube_sparse - ob.GetBackground()).clamp_min(0)
    with PdfPages(BytesIO()) as pdf:
        ob.DisplayField(pdf=pdf)
        check('Field exports one page', pdf.get_pagecount() == 1)
        ob.DisplaySimulation(pdf=pdf)
        check('Comparison and radial profiles export two additional pages', pdf.get_pagecount() == 3)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'plots'
        ob.DisplayField(filename=str(folder / 'field.pdf'))
        ob.DisplaySimulation(filename=folder / 'simulation.pdf')
        check('Filename exports the field and both simulation pages',
              (folder / 'field.pdf').read_bytes().count(b'/Type /Page ') == 1 and
              (folder / 'simulation.pdf').read_bytes().count(b'/Type /Page ') == 2)
    plt.close('all')


def render(n, **kwargs):
    ob = SyntheticObservation(device='cpu')
    i = np.arange(n)
    ob.sources_table = pd.DataFrame({
        'ID': 1000 + i, 'name': [f'S{k}' if k % 2 else '' for k in i],
        'x_peak': 8 + 8 * (i % 10), 'y_peak': 8 + 8 * (i // 10), 'peak_value': i + 1,
    }).sample(frac=1, random_state=42)
    ob.DisplayField(cmap='gray', **kwargs)
    ax = plt.gca()
    plt.close(ax.figure)
    return ax.patches, [t.get_text() for t in ax.texts]


if __name__ == '__main__':
    check_background()
    check_pdf()
    circles, labels = render(100)
    check('100 sources retain all circles and labels', len(circles) == len(labels) == 100)
    full_radius = max(c.radius for c in circles)
    circles, labels = render(101)
    check('Crowded fields shrink all circles', len(circles) == 101 and max(c.radius for c in circles) < full_radius)
    check('Circle outlines are translucent', all(0 < c.get_edgecolor()[3] < 0.9 for c in circles))
    expected = {f'S{k}' if k % 2 else str(1000 + k) for k in range(91, 101)}
    check('Brightest ten names or IDs, independent of row order', len(labels) == 10 and set(labels) == expected)
    circles, labels = render(101, show_markers=False)
    check('Hide the overlay', not circles and not labels)
    circles, labels = render(101, show_markers=False, show_ids=True)
    check('Labels alone', not circles and set(labels) == expected)
    circles, labels = render(101, show_ids=False)
    check('Circles alone', len(circles) == 101 and not labels)
    finish()
