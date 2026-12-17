"""
From the HST catalog of a globular cluster to the source catalog of a MUSE NFM cube (metadata/HST_srcs_<cube>.csv):

1. read the HST catalog with the reader of the cluster (READERS) and, when the cluster has proper motions, move the stars to the epoch
   of the cube;
2. select the stars around the pointing: offsets [arcsec] from the position in the cube header, through the WCS of an HST image;
3. convert the magnitudes to MUSE flux units (synphot). Steps 1-3 are cached per cube (metadata/selected_srcs_<cube>.pkl), and the
   pipeline runs from the cache when the HST files are not on the machine;
4. detect the brightest stars of the MUSE cube;
5. align HST to MUSE: a coarse shift (the pointing of the header is 1.5-2.5" off), then an affine fit on matched pairs;
6. keep the field and FIELD_MARGIN around it, add the brightness columns (HST_catalog.add_brightness) and write the CSV.

The clusters are described in clusters.py; build_HST_catalogs.py runs the pipeline, cell by cell or from the command line.
A cluster of a new survey needs a reader here (READERS) and an entry there; another cluster of a known survey, only the entry.
"""
import os
import glob
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.io import fits
from astropy.time import Time
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.coordinates import SkyCoord, match_coordinates_sky
from scipy.spatial import cKDTree

from tiptorch._config import project_settings
from datasets.MUSE_STD_dataset.STD_dataset_utils import MatchRawWithCubes
from datasets.NFM_globular_clusters.HST_catalog import FIELD_HALF_SIZE, FIELD_MARGIN, HACKS_COLUMNS, PIXEL_SCALE, add_brightness, \
                                                       resolve_shared_matches, select_field

ROOT     = Path(project_settings['MUSE_data_folder']) / 'omega_cluster' # raw_data, reduced_cubes, cached_cubes, metadata, <HST folders>
METADATA = ROOT / 'metadata'
XY       = ['x, [asec]', 'y, [asec]']

REGION_RADIUS = 7 * np.sqrt(2)  # [arcsec] HST stars selected around the pointing: the diagonal of the field and the pointing error
CACHE_VERSION = 2               # of the proper-motion step in the cached selections. 2: one catalog star per proper-motion match
MUSE_units    = u.Unit('1e-20 erg / (s cm2 Angstrom)')


# ------------------------------------------------------- cubes -------------------------------------------------------
def cube_files(cube: str) -> tuple:
    """ (reduced cube, raw file, cache of the cube) of a reduced cube file name """
    matches, _ = MatchRawWithCubes(ROOT / 'raw_data', ROOT / 'reduced_cubes', verbose=False)
    raw = matches.loc[matches['cube'] == cube, 'raw']
    if raw.empty:
        raise FileNotFoundError(f'{cube} has no matched raw file in {ROOT / "raw_data"}.')
    return ROOT / 'reduced_cubes' / cube, ROOT / 'raw_data' / raw.values[0], ROOT / 'cached_cubes' / f'{Path(cube).stem}.pickle'


def cube_pointing(cube_path) -> tuple:
    """ (SkyCoord of the pointing, epoch [Julian year]) from the header of a reduced cube """
    header = fits.getheader(cube_path, 0)
    if 'MJD-OBS' in header:
        epoch = Time(header['MJD-OBS'], format='mjd', scale='utc').jyear
    else:
        epoch = Time(header['DATE-OBS'], format='isot', scale='utc').jyear
    return SkyCoord(header['RA'] * u.deg, header['DEC'] * u.deg), float(epoch)


def cluster_cubes(cluster: dict) -> list:
    """ The reduced cubes (file names, with a matched raw file) that point within cluster['pointing_radius'] of its centre """
    centre = SkyCoord(cluster['center'][0] * u.deg, cluster['center'][1] * u.deg)
    matches, _ = MatchRawWithCubes(ROOT / 'raw_data', ROOT / 'reduced_cubes', verbose=False)
    return sorted(cube for cube in matches['cube']
                  if cube_pointing(ROOT / 'reduced_cubes' / cube)[0].separation(centre).arcsec < cluster['pointing_radius'])


# ------------------------------------------------------ readers ------------------------------------------------------
# A reader returns the astrometry (RA, DEC [deg], indexed by the catalog ID) and the AB magnitudes (one column per filter of
# cluster['bandpasses'], NaN without a measurement) of the whole catalog, with the same rows.

def read_oMEGACat(cluster: dict) -> tuple:
    """ oMEGACat (https://zenodo.org/records/11104046): astrometry.fits and one F*photometry.fits per filter """
    folder = ROOT / cluster['folder']
    astro  = Table.read(str(folder / cluster['catalog']['astrometry'])).to_pandas().set_index('ID')[['RA', 'DEC']]
    mags   = {}
    for file in sorted(glob.glob(str(folder / cluster['catalog']['photometry']))):
        mags[os.path.basename(file)[:5]] = Table.read(file).to_pandas().set_index('ID')['corrected_mag']
    mags = pd.concat(mags, axis=1).reindex(astro.index)
    return astro, mags[list(cluster['bandpasses'])]


def read_HUGS(cluster: dict) -> tuple:
    """ HUGS (https://archive.stsci.edu/prepds/hugs/): one text catalog, the filters in the order of cluster['bandpasses'] """
    filters = list(cluster['bandpasses'])
    columns = ['x_ref', 'y_ref']
    for f in filters:
        columns += [f, f'{f}_rms', f'{f}_qfit', f'{f}_sharp', f'{f}_nfound', f'{f}_ngood']
    columns += ['membership', 'RA', 'DEC', 'ID', 'iteration']

    table = pd.read_csv(ROOT / cluster['folder'] / cluster['catalog'], comment='#', sep=r'\s+', names=columns, engine='python').set_index('ID')
    return table[['RA', 'DEC']], table[filters].replace(-99.9999, np.nan)


READERS = {'oMEGACat': read_oMEGACat, 'HUGS': read_HUGS}


def propagate_proper_motions(astro: pd.DataFrame, cluster: dict, epoch: float) -> pd.DataFrame:
    """
    Moves the stars to `epoch` [Julian year] with the HACKS proper motions (https://archive.stsci.edu/hlsp/hacks) of
    cluster['proper_motions']: {'catalog', 'reference_epoch' [Julian year], 'match_radius' [arcsec]}.
    A star takes the position of its HACKS match, propagated (PMRAC is d(RA cos DEC)/dt [mas/yr]); one star per match, and the
    stars without a match are moved into the frame of the matched ones (HST_catalog.resolve_shared_matches).
    Adds the HACKS columns and the catalog positions RA_HUGS, DEC_HUGS.
    """
    settings = cluster['proper_motions']
    pm = Table.read(str(ROOT / cluster['folder'] / settings['catalog'])).to_pandas()

    stars   = SkyCoord(astro['RA'].to_numpy() * u.deg, astro['DEC'].to_numpy() * u.deg)
    index, separation, _ = match_coordinates_sky(stars, SkyCoord(pm['RA'].to_numpy() * u.deg, pm['DEC'].to_numpy() * u.deg))
    matched = separation.arcsec <= settings['match_radius']
    match   = pm.iloc[index[matched]]

    astro = astro.copy()
    astro[HACKS_COLUMNS] = np.nan
    names = {
        'HACKS_ID': 'ID', 'HACKS_RA_REF': 'RA', 'HACKS_DEC_REF': 'DEC', 'PMRAC': 'PMRAC', 'EPMRAC': 'EPMRAC', 'PMDECC': 'PMDECC',
        'EPMDECC': 'EPMDECC', 'PMA': 'PMRAC', 'EPMA': 'EPMRAC', 'PMD': 'PMDECC', 'EPMD': 'EPMDECC', 'PM_CHI2RX': 'CHI2RX',
        'PM_CHI2RY': 'CHI2RY', 'PM_NF': 'NF', 'PM_NU': 'NU', 'PM_BASELINE': 'TIME', 'PM_CORRFLAG': 'CORRFLAG'
    }
    for column, source in names.items():
        astro.iloc[matched, astro.columns.get_loc(column)] = match[source].to_numpy()
        
    astro.iloc[matched, astro.columns.get_loc('PM_MATCH_SEP_MAS')] = separation.arcsec[matched] * 1e3

    dt = epoch - settings['reference_epoch']
    astro['RA_HUGS'], astro['DEC_HUGS'] = astro['RA'], astro['DEC']
    DEC = match['DEC'].to_numpy(float)
    astro.iloc[matched, astro.columns.get_loc('RA')]  = match['RA'].to_numpy(float) + match['PMRAC'].to_numpy(float) * dt / (3.6e6 * np.cos(np.deg2rad(DEC)))
    astro.iloc[matched, astro.columns.get_loc('DEC')] = DEC + match['PMDECC'].to_numpy(float) * dt / 3.6e6
    return resolve_shared_matches(astro)[0]


# ----------------------------------------------------- selection -----------------------------------------------------
def select_region(astro: pd.DataFrame, mags: pd.DataFrame, image_path, pointing: SkyCoord, radius: float = REGION_RADIUS) -> tuple:
    """
    The stars within radius [arcsec] of the pointing, with their offsets 'x, [asec]', 'y, [asec]' from it along the axes of the HST
    image (its WCS and pixel scale). Returns the astrometry and the magnitudes of the selection.
    """
    wcs    = WCS(fits.getheader(image_path, 0))
    stars  = SkyCoord(astro['RA'].to_numpy() * u.deg, astro['DEC'].to_numpy() * u.deg)
    inside = np.flatnonzero(stars.separation(pointing).arcsec < radius)
    if len(inside) == 0:
        raise ValueError(f'No catalog stars within {radius:.1f}" of the pointing.')

    x, y   = wcs.world_to_pixel(stars[inside])
    x0, y0 = wcs.world_to_pixel(pointing)
    scale  = np.mean(np.abs(proj_plane_pixel_scales(wcs))) * 3600.0
    selected = astro.iloc[inside].copy()
    selected[XY[0]], selected[XY[1]] = (x - x0) * scale, (y - y0) * scale
    return selected, mags.iloc[inside].copy()


def compute_fluxes(mags: pd.DataFrame, cluster: dict) -> tuple:
    """
    Flux densities in MUSE units (1e-20 erg/s/cm²/Å) of flat AB spectra of these magnitudes through the bandpasses of the cluster
    (stsynphot observation modes), and {filter: (pivot, FWHM) [nm]}.
    The synphot reference files (the TRDS tree: comp, mtab) are in the 'filters_folder' of HST_filters_folder.json, in the folder of
    the cluster, or in HST_trds next to the folders of the clusters.
    """
    config, folders = ROOT / cluster['folder'] / 'HST_filters_folder.json', [ROOT / 'HST_trds']
    if config.is_file():
        with open(config, 'r') as f:
            folders.insert(0, Path(json.load(f)['filters_folder']))
    reference = next((folder for folder in folders if (folder / 'mtab').is_dir()), None)
    if reference is None:
        raise FileNotFoundError(f"No synphot reference files (with mtab) in {', '.join(str(folder) for folder in folders)}.")
    os.environ['PYSYN_CDBS'] = str(reference)
    from synphot import Observation, SourceSpectrum
    from synphot.models import ConstFlux1D
    import stsynphot

    fluxes, filters = pd.DataFrame(index=mags.index), {}
    for name, mode in cluster['bandpasses'].items():
        band = stsynphot.band(mode)
        zero_point   = Observation(SourceSpectrum(ConstFlux1D, amplitude=0 * u.ABmag), band).effstim(MUSE_units).value * 1e20
        fluxes[name] = zero_point * 10 ** (-0.4 * mags[name].to_numpy(float))
        filters[name] = (band.pivot().value / 10, band.fwhm().value / 10)
    return fluxes, filters


def _repair_cached_positions(astro: pd.DataFrame) -> pd.DataFrame:
    """
    A selection cached before CACHE_VERSION 2, when the HST files are not here to redo it: the shared proper-motion matches are
    resolved (HST_catalog.resolve_shared_matches) and the moved stars get offsets from their corrected RA, DEC through the WCS as the
    cached offsets give it, linear over the selection (< 1 mas).
    """
    repaired, moved = resolve_shared_matches(astro)
    if moved.any():
        RA0, DEC0 = astro['RA'].median(), astro['DEC'].median()
        sky = lambda t: np.column_stack([(t['RA'] - RA0) * np.cos(np.deg2rad(DEC0)) * 3600, (t['DEC'] - DEC0) * 3600, np.ones(len(t))])
        W, *_ = np.linalg.lstsq(sky(astro), astro[XY].to_numpy(float), rcond=None)
        residual = np.abs(sky(astro) @ W - astro[XY].to_numpy(float)).max()
        if residual > 2e-3:
            raise ValueError(f'The cached offsets are not a linear map of RA, DEC (residual {residual * 1e3:.1f} mas).')
        repaired.iloc[moved, [repaired.columns.get_loc(c) for c in XY]] = sky(repaired.iloc[moved]) @ W
    return repaired


def load_selection(cluster: dict, cube: str, verbose: bool = True) -> dict:
    """
    The HST stars around the pointing of a cube: {'astro' (offsets 'x, [asec]', 'y, [asec]' from the pointing, RA, DEC, proper-motion
    columns), 'mags' (AB), 'fluxes' (MUSE units), 'filters' ({filter: (pivot, FWHM) [nm]})}, the three tables with the same rows.
    From metadata/selected_srcs_<cube>.pkl when it is current; otherwise from the HST files of the cluster, and cached.
    Without the HST files, an outdated cache is repaired (_repair_cached_positions) and left as it is on disk.
    """
    cube_path = ROOT / 'reduced_cubes' / cube
    pointing, epoch = cube_pointing(cube_path)
    cache  = METADATA / f'selected_srcs_{cube_path.stem}.pkl'
    folder = ROOT / cluster['folder']
    moving = cluster.get('proper_motions') is not None

    store = None
    if cache.is_file():
        with open(cache, 'rb') as f:
            store = pickle.load(f)
    current = store is not None and (not moving or (store.get('proper_motion_cache_version') == CACHE_VERSION
                                                    and np.isclose(store.get('proper_motion_epoch_jyear', np.nan), epoch, rtol=0, atol=1e-6)))
    if not current and (folder / cluster['image']).is_file():
        if verbose:
            print(f"Reading the {cluster['reader']} catalog of {cluster['name']}...")
        astro, mags = READERS[cluster['reader']](cluster)
        if moving:
            astro = propagate_proper_motions(astro, cluster, epoch)
        astro, mags = select_region(astro, mags, folder / cluster['image'], pointing)
        fluxes, filters = compute_fluxes(mags, cluster)
        store = {'Astrometry': astro, 'AB magnitudes': mags, 'Fluxes (MUSE units):': fluxes, 'Filters data (pivot, FWHM) [nm]': filters}
        if moving:
            store.update({'proper_motion_applied': True, 'proper_motion_epoch_jyear': epoch,
                          'proper_motion_reference_epoch_jyear': cluster['proper_motions']['reference_epoch'],
                          'proper_motion_cache_version': CACHE_VERSION})
        with open(cache, 'wb') as f:
            pickle.dump(store, f)
        if verbose:
            print(f'{len(astro)} stars selected, cached in {cache}')
    elif store is None:
        raise FileNotFoundError(f"Neither the HST files of {cluster['name']} ({folder / cluster['image']}) nor a cached selection ({cache}).")

    astro = store['Astrometry']
    if not current and not (folder / cluster['image']).is_file():
        if verbose:
            print(f'{cache.name} predates version {CACHE_VERSION} of the proper-motion step and the HST files are not here: repaired in memory.')
        astro = _repair_cached_positions(astro)
    return {'astro': astro, 'mags': store['AB magnitudes'], 'fluxes': store['Fluxes (MUSE units):'],
            'filters': store['Filters data (pivot, FWHM) [nm]']}


# ----------------------------------------------------- alignment -----------------------------------------------------
def detect_MUSE_sources(cube: str, nsigma: float = 25, device=None) -> pd.DataFrame:
    """ The stars detected in the white-light image of the binned cube: offsets x, y [arcsec] from the centre of the valid field, flux """
    from data_processing.MUSE_data_utils import LoadCachedDataMUSE
    from tools.multisources import DetectSources
    from tiptorch._config import default_device

    cube_path, raw_path, cache_path = cube_files(cube)
    cubes, *_ = LoadCachedDataMUSE(raw_path, cube_path, cache_path, save_cache=True, device=default_device if device is None else device)
    detected  = DetectSources(cubes['cube_binned'], nsigma=nsigma)
    rows, columns = np.where(cubes['mask'].cpu().numpy().squeeze() > 0)
    return pd.DataFrame({'x': (detected['x_peak'].to_numpy(float) - columns.mean()) * PIXEL_SCALE,
                         'y': (detected['y_peak'].to_numpy(float) - rows.mean())    * PIXEL_SCALE,
                         'flux': detected['peak_value'].to_numpy(float)})


def coarse_shift(hst: pd.DataFrame, muse: pd.DataFrame, search: float = 5.0, step: float = 0.1) -> tuple:
    """
    The shift (dx, dy) [arcsec] that puts the most bright HST stars on MUSE detections: a vote of the offsets of every pair, in bins
    of `step` over ±search, each pair weighted by the brightness ranks of its two stars; refined to the mean offset of the pairs
    within the winning bin and its neighbours. Rotation and scale (< 0.5°, ~1 % here) only smear the peak.
    Also returns the contrast of the peak, its height over the next highest away from it: below ~2 the match is doubtful.
    """
    # The MUSE detections are the brightest stars of the field: among HST, the brightest of the area a shifted field can cover
    reach = FIELD_HALF_SIZE + search
    area  = hst[(hst['x'].abs() < reach) & (hst['y'].abs() < reach)]
    area  = area.nlargest(int(len(muse) * (reach / FIELD_HALF_SIZE) ** 2), 'flux')

    dx = muse['x'].to_numpy()[:, None] - area['x'].to_numpy()[None, :]
    dy = muse['y'].to_numpy()[:, None] - area['y'].to_numpy()[None, :]
    rank   = lambda f: 1.0 - np.argsort(np.argsort(-f)) / len(f) # 1 for the brightest
    weight = rank(muse['flux'].to_numpy())[:, None] * rank(area['flux'].to_numpy())[None, :]

    edges = np.arange(-search, search + step, step)
    votes, *_ = np.histogram2d(dx.ravel(), dy.ravel(), bins=[edges, edges], weights=weight.ravel())
    votes = sum(np.roll(votes, (i, j), axis=(0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) # a peak across bins
    i, j  = np.unravel_index(np.argmax(votes), votes.shape)
    peak  = np.array([edges[i] + step / 2, edges[j] + step / 2])

    near  = (np.abs(dx - peak[0]) < 1.5 * step) & (np.abs(dy - peak[1]) < 1.5 * step)
    shift = np.array([np.average(dx[near], weights=weight[near]), np.average(dy[near], weights=weight[near])])
    away  = votes.copy()
    away[max(i - 3, 0):i + 4, max(j - 3, 0):j + 4] = 0
    return shift, float(votes[i, j] / away.max())


def fit_affine(hst: pd.DataFrame, muse: pd.DataFrame, start: np.ndarray, max_distance: float = 0.25, max_iters: int = 30, tol: float = 1e-7) -> tuple:
    """
    Affine transform [3, 3] of the HST offsets onto the MUSE ones, from `start`: every MUSE detection is paired with its nearest
    transformed HST star when that star's nearest detection is the same one and they are within max_distance [arcsec]; the pairs,
    weighted by the geometric mean of their fluxes / (1 + distance), give the transform by least squares; repeated until it is stable.
    Returns the transform and the pairs of the last iteration: (HST rows, MUSE rows, distances [arcsec]).
    """
    src, dst = hst[['x', 'y']].to_numpy(float), muse[['x', 'y']].to_numpy(float)
    w_src, w_dst = hst['flux'].to_numpy(float), muse['flux'].to_numpy(float)
    tree_dst = cKDTree(dst)
    M = np.array(start, dtype=float)

    for _ in range(max_iters):
        warped = src @ M[:2, :2].T + M[:2, 2]
        distance, nearest = cKDTree(warped).query(dst) # MUSE -> HST
        _, back  = tree_dst.query(warped)              # HST -> MUSE
        paired   = (back[nearest] == np.arange(len(dst))) & (distance <= max_distance)
        if paired.sum() < 3:
            paired = distance <= max_distance
        if paired.sum() < 3:
            raise ValueError(f'{int(paired.sum())} HST-MUSE pairs within {max_distance}": check the shift (coarse_shift or the settings of the cube).')

        rows   = nearest[paired]
        weight = np.sqrt(np.clip(np.sqrt(w_src[rows] * w_dst[paired]) / (1.0 + distance[paired]), 0, None))[:, None]
        theta, *_ = np.linalg.lstsq(np.column_stack([src[rows], np.ones(len(rows))]) * weight, dst[paired] * weight, rcond=None)
        M_new = np.eye(3)
        M_new[:2, :] = theta.T
        converged, M = np.max(np.abs(M_new - M)) < tol, M_new
        if converged:
            break

    warped = src @ M[:2, :2].T + M[:2, 2]
    return M, (rows, np.flatnonzero(paired), np.hypot(*(warped[rows] - dst[paired]).T))


# ------------------------------------------------------ catalog ------------------------------------------------------
def build_catalog(cluster: dict, cube: str, shift=None, save: bool = True, device=None, verbose: bool = True) -> tuple:
    """
    The catalog of a cube (see the module): the stars of the field and FIELD_MARGIN around it, as HST_catalog.load_sources reads it,
    written to metadata/HST_srcs_<cube>.csv when save is set.
    shift: (dx, dy) [arcsec] of HST onto MUSE before the affine fit, instead of the one of cluster['alignment'][cube stem] or of
    coarse_shift().
    Also returns what the alignment used, for plot_alignment(): {'HST' (all the selection, aligned: x, y, flux), 'MUSE' (detections),
    'transform', 'shift', 'contrast' (of the coarse shift, None when it is given), 'pairs', 'rms' [arcsec]}.
    """
    stem = Path(cube).stem
    cube_files(cube) # raises here, before the catalog is read, for a cube that cannot be loaded
    selection = load_selection(cluster, cube, verbose)
    astro, mags, fluxes = selection['astro'], selection['mags'], selection['fluxes']
    muse = detect_MUSE_sources(cube, device=device)

    hst = pd.DataFrame({'x': astro[XY[0]].to_numpy(float), 'y': astro[XY[1]].to_numpy(float), 'flux': fluxes.sum(axis=1).to_numpy(float)})
    settings = cluster.get('alignment', {}).get(stem, {})
    contrast = None
    if shift is None:
        shift = settings.get('shift')
    if shift is None:
        shift, contrast = coarse_shift(hst, muse)
        if contrast < 2 and verbose:
            print(f"Warning: the coarse HST-MUSE shift of {stem} is doubtful (contrast {contrast:.1f}): check plot_alignment() or set "
                  f"cluster['alignment']['{stem}'] = {{'shift': (dx, dy)}}.")
    start = np.eye(3)
    start[:2, 2] = shift
    transform, pairs = fit_affine(hst, muse, start, max_distance=settings.get('max_distance', cluster.get('max_distance', 0.25)))
    hst[['x', 'y']] = hst[['x', 'y']].to_numpy() @ transform[:2, :2].T + transform[:2, 2]
    rms = float(np.sqrt(np.mean(pairs[2] ** 2)))

    # By position: catalog IDs can repeat (HUGS)
    table = astro.drop(columns=['RA', 'DEC'])
    table = table[XY + [column for column in table.columns if column not in XY]]
    table[XY] = hst[['x', 'y']].to_numpy()
    table['flux (total, normalized)'] = hst['flux'].to_numpy()
    for name in fluxes.columns:
        table[name] = fluxes[name].to_numpy()
    table['_row'] = np.arange(len(table))
    table = select_field(table, FIELD_MARGIN)
    table = add_brightness(table, mags, fluxes, rows=table['_row']).drop(columns='_row')
    table = table.sort_values('flux (MUSE band)', ascending=False, na_position='last')
    table.index.name = 'ID'

    if verbose:
        print(f"{stem}: {len(table)} stars ({len(select_field(table, 0.0))} in the field), shift ({shift[0]:+.3f}, {shift[1]:+.3f})\""
              + (f' (contrast {contrast:.1f})' if contrast is not None else '') + f", {len(pairs[0])} HST-MUSE pairs, rms {rms * 1e3:.1f} mas")
    if save:
        table.to_csv(METADATA / f'HST_srcs_{stem}.csv', index=True, index_label='ID')
        if verbose:
            print(f"Saved to {METADATA / f'HST_srcs_{stem}.csv'}")
    return table, {'HST': hst, 'MUSE': muse, 'transform': transform, 'shift': np.asarray(shift, dtype=float), 'contrast': contrast,
                   'pairs': pairs, 'rms': rms}


# ------------------------------------------------------- plots -------------------------------------------------------
def plot_selection(cluster: dict, cube: str, selection: dict, half_size: float = 11.0):
    """ The selected HST stars on the HST image around the pointing of the cube (needs the HST image of the cluster) """
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from astropy.nddata import Cutout2D

    image_path = ROOT / cluster['folder'] / cluster['image']
    with fits.open(image_path, memmap=True) as hdul:
        image, wcs = hdul[0].data, WCS(hdul[0].header)
    pointing, _ = cube_pointing(ROOT / 'reduced_cubes' / cube)
    scale  = np.mean(np.abs(proj_plane_pixel_scales(wcs))) * 3600.0
    cutout = Cutout2D(image, position=wcs.world_to_pixel(pointing), size=2 * int(half_size / scale))
    extent = np.array([-1, 1, -1, 1]) * cutout.shape[0] / 2 * scale

    fig, ax = plt.subplots(figsize=(8, 8))
    positive = cutout.data[cutout.data > 0]
    ax.imshow(cutout.data, origin='lower', extent=extent, cmap='Greys', norm=colors.LogNorm(*np.percentile(positive, [50, 99.9])))
    ax.scatter(selection['astro'][XY[0]], selection['astro'][XY[1]], s=40, facecolors='none', edgecolors='red', linewidths=0.5,
               label=f"{len(selection['astro'])} stars")
    ax.scatter(0, 0, marker='+', color='green', s=120, label='MUSE pointing (header)')
    ax.set(xlabel='x [arcsec]', ylabel='y [arcsec]', title=f"{cluster['name']}: HST stars around {cube}")
    ax.legend(loc='upper right')
    return fig


def plot_alignment(alignment: dict, title: str = ''):
    """ The aligned HST stars (blue), the MUSE detections (red) and the pairs of the affine fit (black), sizes following the fluxes """
    import matplotlib.pyplot as plt

    hst, muse = alignment['HST'], alignment['MUSE']
    limit = FIELD_HALF_SIZE + FIELD_MARGIN
    hst   = hst[(hst['x'].abs() < limit + 0.5) & (hst['y'].abs() < limit + 0.5)]
    size  = lambda flux, top: 400 * np.clip(flux / top, 0, None) ** 0.6 + 3
    rows, detections, _ = alignment['pairs']

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(hst['x'], hst['y'], s=size(hst['flux'], hst['flux'].max()), facecolors='none', edgecolors='tab:blue', linewidths=0.6, label='HST, aligned')
    ax.scatter(muse['x'], muse['y'], s=size(muse['flux'], muse['flux'].max()) / 4, color='tab:red', alpha=0.5, linewidths=0, label='MUSE detections')
    ax.scatter(alignment['HST'].iloc[rows]['x'], alignment['HST'].iloc[rows]['y'], s=6, color='k', marker='x', linewidths=0.6,
               label=f"{len(rows)} pairs, rms {alignment['rms'] * 1e3:.0f} mas")
    for half, style, label in [(FIELD_HALF_SIZE, '--', 'NFM field'), (limit, ':', 'field + margin')]:
        ax.plot(np.array([-1, -1, 1, 1, -1]) * half, np.array([-1, 1, 1, -1, -1]) * half, color='k', linestyle=style, linewidth=0.8, label=label)
    ax.set(aspect='equal', xlabel='x [arcsec]', ylabel='y [arcsec]', title=title)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.3)
    return fig
