"""
HST source catalogs of the MUSE NFM globular-cluster fields (ω Cen, NGC 0104, NGC 6441): the field selection, one consistent brightness
for every star, and the source table of MUSEObservation.

The catalogs (metadata/HST_srcs_<cube>.csv, written by the scripts HST_NFM_*.py or rebuilt from their caches by rebuild_HST_catalogs.py)
hold, per star: the offsets 'x, [asec]', 'y, [asec]' from the field centre (HST aligned to MUSE), the flux density of every HST filter in
MUSE units (NaN where the filter has no measurement), 'flux (total, normalized)' (the sum over the measured filters, used by the
alignment), and two columns written by add_brightness():
- 'flux (MUSE band)': the mean flux density in F606W and F814W, which bracket the NFM range; a filter without a measurement is predicted
  from the star's other filters, so the brightness of a star does not depend on how many filters measured it. NaN without photometry.
- 'N filters': the number of filters that measured the star.

Every star with a position is kept, including the stars within FIELD_MARGIN outside the field, whose halos reach into it; load_sources()
leaves those out by default (see there).
"""
from pathlib import Path

import numpy as np
import pandas as pd

FIELD_HALF_SIZE = 3.75  # [arcsec] half the side of the NFM field
FIELD_MARGIN    = 0.6   # [arcsec] kept outside the field. MUSEObservation keeps a source while 30 % of its 111 px box is valid: ~22 px out
MUSE_BANDS      = ('F606W', 'F814W')
PIXEL_SCALE     = 0.025 # [arcsec / pix] MUSE NFM


def select_field(table: pd.DataFrame, margin: float = FIELD_MARGIN, x: str = 'x, [asec]', y: str = 'y, [asec]') -> pd.DataFrame:
    """ The stars within the NFM field and a margin [arcsec] around it """
    limit = FIELD_HALF_SIZE + margin
    return table[(table[x].abs() < limit) & (table[y].abs() < limit)]


HACKS_COLUMNS = ['HACKS_ID', 'HACKS_RA_REF', 'HACKS_DEC_REF', 'PMRAC', 'EPMRAC', 'PMDECC', 'EPMDECC', 'PMA', 'EPMA', 'PMD', 'EPMD',
                 'PM_CHI2RX', 'PM_CHI2RY', 'PM_NF', 'PM_NU', 'PM_BASELINE', 'PM_CORRFLAG', 'PM_MATCH_SEP_MAS']


def resolve_shared_matches(astro: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Repairs the HACKS proper-motion step of HST_NFM_NGC_*.py (apply_hacks_proper_motion), which gives every HUGS star the propagated
    position of its nearest HACKS star within 0.1": the HUGS stars around one HACKS star all land on it (~200-300 shared matches per
    field, the others 40-100 mas away). Only the nearest HUGS star keeps the match; the others, like the stars without a match, are put
    at their HUGS position moved by the median shift of the matched stars (the frame of the propagated positions, 5-8 mas).
    Updates RA and DEC (and clears the HACKS columns of the lost matches); returns the table and a mask of the rows whose position moved.
    A table without HACKS columns is returned unchanged.
    """
    if 'HACKS_ID' not in astro:
        return astro, np.zeros(len(astro), dtype=bool)

    a = astro.reset_index() # by position: the HUGS IDs repeat a few labels
    matched = a['HACKS_ID'].notna().to_numpy()
    kept    = np.zeros(len(a), dtype=bool)
    kept[a[matched].groupby('HACKS_ID')['PM_MATCH_SEP_MAS'].idxmin().to_numpy()] = True
    lost    = matched & ~kept

    shift_RA  = np.median(a.loc[kept, 'RA']  - a.loc[kept, 'RA_HUGS'])
    shift_DEC = np.median(a.loc[kept, 'DEC'] - a.loc[kept, 'DEC_HUGS'])
    moved = ~kept
    a.loc[moved, 'RA']  = a.loc[moved, 'RA_HUGS']  + shift_RA
    a.loc[moved, 'DEC'] = a.loc[moved, 'DEC_HUGS'] + shift_DEC
    a.loc[lost, [c for c in HACKS_COLUMNS if c in a]] = np.nan

    return a.set_index(astro.index.name or 'index'), moved


def fill_magnitudes(mags: pd.DataFrame, targets=None, bin_width: float = 0.5, min_count: int = 10) -> pd.DataFrame:
    """
    Predicts the missing magnitudes of the targets filters (default: all) from the other filters of the same star.
    For every pair of filters (t, p), the colour t - p is the running median over the stars that have both, in bins of p of bin_width
    [mag] (bins of min_count stars at least, constant beyond the first and last bins); its scatter (1.48 MAD) weights the predictions of
    the available filters p, which are averaged. Measured magnitudes are kept. Rows without any measurement stay NaN.
    Use as many stars as possible (the whole HST selection around the field, not the field only) to measure the colours.
    """
    targets = list(mags.columns) if targets is None else list(targets)
    filled  = mags.copy()

    for t in targets:
        missing = mags[t].isna().to_numpy()
        if not missing.any():
            continue
        sum_w, sum_wm = np.zeros(missing.sum()), np.zeros(missing.sum())

        for p in mags.columns:
            if p == t:
                continue
            both = (mags[t].notna() & mags[p].notna()).to_numpy()
            if both.sum() < min_count:
                continue
            m_p, colour = mags[p].to_numpy()[both], (mags[t] - mags[p]).to_numpy()[both]

            edges   = np.arange(np.floor(m_p.min()), np.ceil(m_p.max()) + bin_width, bin_width)
            centres, medians, scatters = [], [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                in_bin = (m_p >= lo) & (m_p < hi)
                if in_bin.sum() >= min_count:
                    c = colour[in_bin]
                    centres.append(np.median(m_p[in_bin]))
                    medians.append(np.median(c))
                    scatters.append(max(1.4826 * np.median(np.abs(c - np.median(c))), 0.05))
            if not centres:
                continue

            m_p_missing = mags[p].to_numpy()[missing]
            available   = np.isfinite(m_p_missing)
            prediction  = m_p_missing[available] + np.interp(m_p_missing[available], centres, medians)
            weight      = 1.0 / np.interp(m_p_missing[available], centres, scatters) ** 2
            sum_w [available] += weight
            sum_wm[available] += weight * prediction

        predicted = np.full(missing.sum(), np.nan)
        predicted[sum_w > 0] = sum_wm[sum_w > 0] / sum_w[sum_w > 0]
        filled.loc[missing, t] = predicted

    return filled


def zero_points(mags: pd.DataFrame, fluxes: pd.DataFrame) -> pd.Series:
    """ Flux density of magnitude 0 per filter, in the units of fluxes: flux = zp · 10^(-0.4 m) (flat AB spectrum, as the catalogs) """
    return pd.Series({f: np.nanmedian(fluxes[f] * 10 ** (0.4 * mags[f])) for f in mags.columns})


def add_brightness(table: pd.DataFrame, mags: pd.DataFrame, fluxes: pd.DataFrame, rows=None, bands=MUSE_BANDS) -> pd.DataFrame:
    """
    Adds 'flux (MUSE band)' and 'N filters' (see the module) to the rows of table. mags and fluxes: AB magnitudes and flux densities
    of the whole HST selection, from which the colours of fill_magnitudes() are measured. rows: positions of the stars of table in mags
    and fluxes (the HUGS IDs repeat a few labels); default: by the labels of table.
    """
    filled = fill_magnitudes(mags, targets=bands)
    zp     = zero_points(mags, fluxes)
    band_flux = np.mean([zp[b] * 10 ** (-0.4 * filled[b].to_numpy(float)) for b in bands], axis=0)
    rows = mags.index.get_indexer(table.index) if rows is None else np.asarray(rows, dtype=int)
    if (rows < 0).any():
        raise KeyError(f'{int((rows < 0).sum())} stars of the table have no photometry rows.')

    table = table.copy()
    table['flux (MUSE band)'] = band_flux[rows]
    table['N filters'] = mags.notna().sum(axis=1).to_numpy()[rows]
    return table


def merge_close_sources(sources: pd.DataFrame, radius: float) -> pd.DataFrame:
    """
    Merges the sources closer than radius [pix] (chains included) into their brightest member: position weighted by peak_value, sum of
    the peak_values, 'N merged' members. Such pairs are duplicates or unresolved: as two sources, their fluxes are degenerate.
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    xy    = sources[['x_peak', 'y_peak']].to_numpy(float)
    pairs = cKDTree(xy).query_pairs(radius, output_type='ndarray')
    sources = sources.assign(**{'N merged': 1})
    if len(pairs) == 0:
        return sources

    _, group = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy))), directed=False)
    flux    = sources['peak_value'].to_numpy(float)
    members = pd.DataFrame({'group': group, 'flux': flux, 'wx': xy[:, 0] * flux, 'wy': xy[:, 1] * flux, 'row': np.arange(len(xy))})
    by_group = members.groupby('group')
    sums     = by_group[['flux', 'wx', 'wy']].sum()
    primary  = members.loc[by_group['flux'].idxmax(), 'row'].to_numpy()

    merged = sources.iloc[primary].copy()
    merged['x_peak']     = (sums['wx'] / sums['flux']).to_numpy()
    merged['y_peak']     = (sums['wy'] / sums['flux']).to_numpy()
    merged['peak_value'] = sums['flux'].to_numpy()
    merged['N merged']   = by_group.size().to_numpy()
    return merged.sort_values('peak_value', ascending=False)


def load_sources(csv_path, field_center, valid_mask=None, outside: str = 'drop', merge_radius: float = 1.0) -> pd.DataFrame:
    """
    Source table of MUSEObservation from an HST catalog: x_peak, y_peak [pix of the cube], peak_value ('flux (MUSE band)'), weight,
    'HST ID' and 'N merged'; catalog labels that are not integers ('R0012465') go to 'name', with the IDs 0, 1, ...
    field_center: [x, y] pixel of the zero offset (MUSEObservation.field_center).
    valid_mask: [H, W] (or [1, H, W]) of the valid field. The stars outside it (FIELD_MARGIN of the catalog):
    - outside='drop' (default): left out;
    - outside='simulate': simulated with weight 0 (not in the PSF fit), for their halos. Their fluxes are then solved from their wings
      only, which does not constrain them: on .303 and d33feab3 they come out 2-20 times their HST fluxes or zero, and over-subtract the
      edge of the field. Use it once their fluxes can be tied to HST.
    merge_radius [pix]: closer stars become one source (merge_close_sources).
    Stars without photometry get the brightness of the faintest star and weight 0: they are simulated, and MUSEObservation solves their
    fluxes like the others.
    """
    if outside not in ('drop', 'simulate'):
        raise ValueError(f"outside must be 'drop' or 'simulate', got {outside!r}.")
    table = pd.read_csv(csv_path).set_index('ID')
    if 'flux (MUSE band)' not in table:
        raise KeyError(f"{Path(csv_path).name} has no 'flux (MUSE band)': rebuild it with datasets/NFM_globular_clusters/rebuild_HST_catalogs.py.")
    table = table[np.isfinite(table['x, [asec]']) & np.isfinite(table['y, [asec]'])]

    x0, y0  = np.asarray(field_center, dtype=float).ravel()
    sources = pd.DataFrame(index=table.index)
    sources['x_peak'] = table['x, [asec]'] / PIXEL_SCALE + x0
    sources['y_peak'] = table['y, [asec]'] / PIXEL_SCALE + y0
    brightness = table['flux (MUSE band)']
    sources['peak_value'] = brightness.fillna(brightness.min())
    sources['weight']     = np.where(brightness.notna(), 1.0, 0.0)
    sources['HST ID']     = sources.index

    if valid_mask is not None:
        mask = np.asarray(valid_mask.cpu() if hasattr(valid_mask, 'cpu') else valid_mask).squeeze() > 0
        xs, ys = np.rint(sources['x_peak'].to_numpy()).astype(int), np.rint(sources['y_peak'].to_numpy()).astype(int)
        inside = (xs >= 0) & (xs < mask.shape[1]) & (ys >= 0) & (ys < mask.shape[0])
        inside[inside] = mask[ys[inside], xs[inside]]
        if outside == 'drop':
            sources = sources[inside]
        else:
            sources.loc[~inside, 'weight'] = 0.0

    if merge_radius:
        sources = merge_close_sources(sources, merge_radius)

    if not pd.api.types.is_integer_dtype(sources.index):
        # MUSEObservation needs integer IDs
        sources['name'] = sources.index.astype(str)
        sources.index   = pd.RangeIndex(len(sources), name='ID')
    return sources
