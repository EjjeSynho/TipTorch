"""
The globular clusters with HST catalogs for the MUSE NFM cubes (HST_pipeline.py). An entry holds:

- name            : for the messages and the plots
- folder          : the HST files of the cluster, under MUSE_data_folder/omega_cluster
- center          : (RA, DEC) [deg]; the cubes pointing within pointing_radius [arcsec] of it belong to the cluster
- reader          : the catalog format, a key of HST_pipeline.READERS
- catalog         : the catalog files, as the reader takes them
- bandpasses      : {filter: stsynphot observation mode}, in the order of the catalog columns where the reader needs it (HUGS)
- image           : an HST image of the field: its WCS gives the offsets of the stars from the pointing
- proper_motions  : optional, {'catalog', 'reference_epoch' [Julian year], 'match_radius' [arcsec]} (HACKS format)
- max_distance    : optional [arcsec], the largest HST-MUSE separation of a pair of the affine fit (default 0.25)
- alignment       : optional, per cube stem: {'shift': (dx, dy) [arcsec]} instead of the automatic coarse shift, and / or 'max_distance'
"""

CLUSTERS = {
    'omega_cen': {
        'name':   'ω Cen',
        'folder': 'OmegaCentaury_data',
        'center': (201.697, -47.479472),
        'pointing_radius': 60,
        'reader':  'oMEGACat', # https://zenodo.org/records/11104046
        'catalog': {'astrometry': 'astrometry.fits', 'photometry': 'F*photometry.fits'},
        'bandpasses': {
            'F435W': 'ACS,WFC1,F435W',
            'F606W': 'ACS,WFC1,F606W',
            'F625W': 'ACS,WFC1,F625W',
            'F658N': 'ACS,WFC1,F658N',
            'F814W': 'ACS,WFC1,F814W',
        },
        'image': 'F606W_stacked_image.fits',
    },

    'NGC0104': {
        'name':   'NGC 0104',
        'folder': 'NGC0104_data',
        'center': (6.023625, -72.081276),
        'pointing_radius': 60,
        'reader':  'HUGS', # https://archive.stsci.edu/prepds/hugs/, proper motions: https://archive.stsci.edu/hlsp/hacks
        'catalog': 'hlsp_hugs_hst_wfc3-uvis-acs-wfc_ngc0104_multi_v1_catalog-meth1.txt',
        'bandpasses': {
            'F275W': 'WFC3,UVIS1,F275W',
            'F336W': 'WFC3,UVIS1,F336W',
            'F435W': 'ACS,WFC1,F435W',
            'F606W': 'ACS,WFC1,F606W',
            'F814W': 'ACS,WFC1,F814W',
        },
        'image': 'hlsp_hugs_hst_acs-wfc_ngc0104_f435w_v1_stack-0100s.fits',
        'proper_motions': {'catalog': 'hlsp_hacks_hst_acs-wfc3_ngc0104_multi_v1.0_pm-catalog.fits', 'reference_epoch': 2010.0, 'match_radius': 0.10},
    },

    'NGC6441': {
        'name':   'NGC 6441',
        'folder': 'NGC6441_data',
        'center': (267.554417, -37.051444),
        'pointing_radius': 60,
        'reader':  'HUGS',
        'catalog': 'hlsp_hugs_hst_wfc3-uvis-acs-wfc_ngc6441_multi_v1_catalog-meth1.txt',
        'bandpasses': {
            'F275W': 'WFC3,UVIS1,F275W',
            'F336W': 'WFC3,UVIS1,F336W',
            'F438W': 'WFC3,UVIS1,F438W',
            'F606W': 'ACS,WFC1,F606W',
            'F814W': 'ACS,WFC1,F814W',
        },
        'image': 'hlsp_hugs_hst_wfc3-uvis_ngc6441_f438w_v1_stack-0128s.fits',
        'proper_motions': {'catalog': 'hlsp_hacks_hst_acs-wfc3_ngc6441_multi_v1.0_pm-catalog.fits', 'reference_epoch': 2009.1, 'match_radius': 0.10},
    },
}
