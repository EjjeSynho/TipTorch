#%%
"""
Builds the HST source catalogs of the MUSE NFM globular-cluster cubes (metadata/HST_srcs_<cube>.csv) with HST_pipeline.py.

From the command line, for every cube of a cluster or for the named ones:

    python datasets/NFM_globular_clusters/build_HST_catalogs.py --cluster NGC6441 [--cubes name.fits ...] [--shift dx dy]
                                                                 [--dry-run] [--plots folder] [--device cuda:0]

or cell by cell, to check the selection and the alignment of one cube before saving its catalog. The clusters are in clusters.py.
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

INTERACTIVE = 'get_ipython' in globals()
if INTERACTIVE:
    get_ipython().run_line_magic('reload_ext', 'autoreload')
    get_ipython().run_line_magic('autoreload', '2')

import torch

from datasets.NFM_globular_clusters.clusters import CLUSTERS
from datasets.NFM_globular_clusters import HST_pipeline as pipeline


def main():
    parser = argparse.ArgumentParser(description='HST source catalogs of the MUSE NFM globular-cluster cubes')
    parser.add_argument('--cluster', required=True, choices=list(CLUSTERS))
    parser.add_argument('--cubes',   nargs='+', default=None, help='reduced cube file names (default: every cube of the cluster)')
    parser.add_argument('--shift',   nargs=2, type=float, default=None, metavar=('dx', 'dy'),
                        help='[arcsec] HST onto MUSE before the affine fit, for one cube, instead of the automatic one')
    parser.add_argument('--dry-run', action='store_true', help='do not write the catalogs')
    parser.add_argument('--plots',   default=None, help='folder for the alignment plots')
    parser.add_argument('--device',  default=None, help='device that loads the MUSE cube (default: the default device)')
    args = parser.parse_args()

    cluster = CLUSTERS[args.cluster]
    cubes   = args.cubes or pipeline.cluster_cubes(cluster)
    if args.shift is not None and len(cubes) != 1:
        parser.error('--shift needs exactly one cube (--cubes).')

    for cube in cubes:
        try:
            _, alignment = pipeline.build_catalog(cluster, cube, shift=args.shift, save=not args.dry_run,
                                                  device=torch.device(args.device) if args.device else None)
        except FileNotFoundError as error: # a cube without HST files nor a cached selection
            print(f'{cube} skipped: {error}')
            continue
        if args.plots:
            import matplotlib
            matplotlib.use('Agg')
            Path(args.plots).mkdir(parents=True, exist_ok=True)
            figure = pipeline.plot_alignment(alignment, title=f"{cluster['name']}: {cube}")
            figure.savefig(Path(args.plots) / f'HST_alignment_{Path(cube).stem}.png', dpi=130)


if __name__ == '__main__' and not INTERACTIVE:
    main()
    raise SystemExit


#%% Cluster and cube
cluster = CLUSTERS['omega_cen']
cubes   = pipeline.cluster_cubes(cluster)
print(cubes)
cube = cubes[0]

#%% HST stars around the pointing (cached per cube). The plot needs the HST image of the cluster.
selection = pipeline.load_selection(cluster, cube)
if (pipeline.ROOT / cluster['folder'] / cluster['image']).is_file():
    pipeline.plot_selection(cluster, cube, selection)

#%% Alignment and catalog, not saved yet. The coarse shift is automatic: a contrast below ~2, few pairs or a large rms call for a look
# at the plot, and for shift=(dx, dy) here or in the 'alignment' of the cluster in clusters.py.
catalog, alignment = pipeline.build_catalog(cluster, cube, shift=None, save=False)
pipeline.plot_alignment(alignment, title=f"{cluster['name']}: {cube}")
catalog

#%% Save the catalog
catalog.to_csv(pipeline.METADATA / f'HST_srcs_{Path(cube).stem}.csv', index=True, index_label='ID')
