"""
Rebuilds the HST catalogs of the NFM globular-cluster cubes (metadata/HST_srcs_<cube>.csv) from the cached HST selections
(metadata/selected_srcs_<cube>.pkl), without the interactive alignment of HST_NFM_omega_cen.py / HST_NFM_NGC_*.py:

- the HST -> MUSE transform (pre-alignment offsets and affine fit) is recovered from the positions of the current catalog, so the
  alignment is unchanged, and applied to the whole selection;
- the field cut keeps FIELD_MARGIN outside the field (the scripts cut 0.1" inside it);
- 'flux (MUSE band)' and 'N filters' are added (HST_catalog.add_brightness).

Every column of the stars of the current catalog is checked against the rebuilt one before writing.

    python datasets/NFM_globular_clusters/rebuild_HST_catalogs.py [--write] [--margin 0.6] [cube stems ...]

Without --write, only the summary is printed.
"""
import sys
import pickle
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tiptorch._config import project_settings
from datasets.NFM_globular_clusters.HST_catalog import FIELD_MARGIN, HACKS_COLUMNS, add_brightness, resolve_shared_matches, select_field

METADATA = Path(project_settings['MUSE_data_folder']) / 'omega_cluster' / 'metadata'
XY = ['x, [asec]', 'y, [asec]']


def recover_transform(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """ Affine [2, 3] with dst = A @ [x, y, 1], by least squares, and the largest residual [arcsec] """
    homog = np.column_stack([src, np.ones(len(src))])
    A, *_ = np.linalg.lstsq(homog, dst, rcond=None)
    return A.T, float(np.abs(homog @ A - dst).max())


def rebuild(stem: str, margin: float) -> tuple[pd.DataFrame, dict]:
    with open(METADATA / f'selected_srcs_{stem}.pkl', 'rb') as f:
        store = pickle.load(f)
    astro, mags, fluxes = store['Astrometry'], store['AB magnitudes'], store['Fluxes (MUSE units):']
    # HUGS repeats a few IDs, far from the fields: keep the first
    unique = ~astro.index.duplicated()
    astro, mags, fluxes = astro[unique], mags[unique], fluxes[unique]
    current = pd.read_csv(METADATA / f'HST_srcs_{stem}.csv').set_index('ID')

    # Shared HACKS matches (NGC 0104, NGC 6441): moved stars get offsets from their corrected RA, DEC through the WCS of the script,
    # linear over the selection (< 1 mas)
    repaired, moved = resolve_shared_matches(astro)
    if moved.any():
        cos_dec = np.cos(np.deg2rad(astro['DEC'].median()))
        sky = lambda t: np.column_stack([(t['RA'] - astro['RA'].median()) * cos_dec * 3600, (t['DEC'] - astro['DEC'].median()) * 3600])
        WCS, wcs_residual = recover_transform(sky(astro), astro[XY].to_numpy(float))
        if wcs_residual > 2e-3:
            raise ValueError(f'{stem}: the cached offsets are not a linear map of RA, DEC (residual {wcs_residual * 1e3:.1f} mas).')
        repaired.loc[moved, XY] = np.column_stack([sky(repaired.loc[moved]), np.ones(moved.sum())]) @ WCS.T
    moved = pd.Series(moved, index=astro.index)

    # The HST -> MUSE transform, from the stars that keep their positions
    common = current.index.intersection(astro.index)
    if len(common) != len(current):
        raise ValueError(f'{stem}: {len(current) - len(common)} stars of the catalog are not in the cached selection.')
    still  = common[~moved[common].to_numpy()]
    A, residual = recover_transform(astro.loc[still, XY].to_numpy(float), current.loc[still, XY].to_numpy(float))
    if residual > 1e-6:
        raise ValueError(f'{stem}: the catalog positions are not an affine map of the cached ones (residual {residual:.2e}").')

    table = repaired.drop(columns=['RA', 'DEC'])
    table[XY] = np.column_stack([table[XY].to_numpy(float), np.ones(len(table))]) @ A.T
    table['flux (total, normalized)'] = fluxes.sum(axis=1)
    for f in fluxes.columns:
        table[f] = fluxes[f]
    table = select_field(table, margin)
    table = add_brightness(table, mags, fluxes)
    table = table.sort_values('flux (MUSE band)', ascending=False, na_position='last')

    # The stars of the current catalog must come out unchanged, but for the positions and HACKS columns of the repaired ones
    present = current.index.intersection(table.index)
    gone    = current.index.difference(table.index)
    if (~moved[gone]).any():
        raise ValueError(f'{stem}: {int((~moved[gone]).sum())} stars of the catalog fall outside the rebuilt selection.')
    old, new = current.loc[present], table.loc[present, current.columns]
    repositioned = moved[present].to_numpy()
    for c in current.columns:
        a, b = old[c], new[c]
        if c in XY or c in HACKS_COLUMNS:
            a, b = a[~repositioned], b[~repositioned]
        if pd.api.types.is_numeric_dtype(a):
            same = np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True)
        else:
            same = (a.astype(str) == b.astype(str)).to_numpy()
        if not same.all():
            raise ValueError(f'{stem}: column {c!r} differs for {int((~same).sum())} stars of the catalog.')

    in_field   = select_field(table, 0.0)
    out        = table.index.difference(in_field.index)
    brightness = table['flux (MUSE band)']
    rank       = brightness.rank(ascending=False)
    original   = [c for c in current.columns if c not in ('flux (MUSE band)', 'N filters')]
    old_loader = current.index[current[original].notna().all(axis=1)].intersection(table.index) # what .dropna() kept when loading
    summary = {
        'cube': stem, 'catalog': len(current), 'old loader': len(old_loader), 'rebuilt': len(table), 'in field': len(in_field),
        'margin': len(out), 'top 50 missed by the old loader': int((rank.drop(old_loader) <= 50).sum()), 'of which in margin': int((rank[out] <= 50).sum()),
        'positions repaired': int(moved[table.index].sum()),
        'F606W/F814W predicted': int(((table['N filters'] > 0) & table[['F606W', 'F814W']].isna().any(axis=1)).sum()),
        'no photometry': int(brightness.isna().sum()),
        'transform residual ["]': f'{residual:.1e}',
    }
    return table, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rebuild the HST catalogs of the NFM globular-cluster cubes')
    parser.add_argument('stems', nargs='*', help='cube stems (default: every cached selection with a catalog)')
    parser.add_argument('--margin', type=float, default=FIELD_MARGIN, help='[arcsec] kept outside the field')
    parser.add_argument('--write',  action='store_true', help='overwrite the catalogs (archive them first)')
    args = parser.parse_args()

    stems = args.stems or sorted(p.stem.replace('selected_srcs_', '') for p in METADATA.glob('selected_srcs_*.pkl')
                                 if (METADATA / f"HST_srcs_{p.stem.replace('selected_srcs_', '')}.csv").is_file())
    summaries = []
    for stem in stems:
        table, summary = rebuild(stem, args.margin)
        summaries.append(summary)
        if args.write:
            table.to_csv(METADATA / f'HST_srcs_{stem}.csv', index=True, index_label='ID')

    pd.set_option('display.width', 250)
    print(pd.DataFrame(summaries).set_index('cube').to_string())
    print('Written.' if args.write else 'Dry run: nothing written (--write to overwrite the catalogs).')
