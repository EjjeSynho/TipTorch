#%%
import sys, os

from tiptorch._config import default_device, xp, use_cupy, default_torch_type, DATA_FOLDER, project_settings

import pickle
import os
import datetime
import requests
import torch
import torch.nn.functional as F
import json
import pandas as pd
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord, EarthLocation
from tqdm import tqdm
from astropy.io import fits
from io import StringIO
from skimage.restoration import inpaint
from photutils.background import Background2D, MedianBackground
from astropy.io import fits
from scipy.ndimage import binary_dilation
from pathlib import Path
from tiptorch.tools.utils import GetROIaroundMax, GetJmag, check_framework, recompute_Cn2_Kmeans, rad2arc
from data_processing.Cn2_profile import Cn2Grid, ALT_COLS, FRAC_COLS
# The median Cn2 profile, the Cn2 grid and the LGS / IRLOS archive tables come from the distributed calibrator bundle (see NFM_bundle)
from data_processing.NFM_bundle import load_median_Cn2_profile, load_bundle_Cn2_grid, archive_table_csv, archive_cache_path

# Reduction of the AOF Cn2 profile to the PSF-model layers and the calibrator features, used by default by InitNFMConfig (configs) and
# reduce_dataframe (telemetry features); both must agree with the dataset cache the calibrator was trained on:
#   'kmeans': weighted K-means into 3 layers with free altitudes (features Cn2_alt/frac_binned_2/3), the mechanism of the current datasets
#   'grid':   repaired profile reprojected onto 3 layers at fixed altitudes, the same for all samples (features Cn2_grid_1..3), see
#             data_processing.Cn2_profile and agents/execplans/cn2-fixed-grid-execplan.md
CN2_BINNING = 'kmeans'
from tools.plotting import wavelength_to_RGB
from tiptorch.managers.config_manager import ConfigManager
from scipy.ndimage import rotate
import logging


from typing import Optional, Tuple, Callable

datalab_available = False
try:
    import dlt
    from elasticsearch import Elasticsearch
    from elasticsearch_dsl import Search
    
    es = Elasticsearch(hosts=['datalab.pl.eso.org'])

    es.info() # Test the connection to the Elasticearch server
    datalab_available = True
    logging.info('Succesfully connected to ESO datalab')
    
except ImportError:
    logging.info('Elasticsearch packages are not available: cannot read from datalab') # optional, ESO-internal: no warning at every import
    
except Exception as e:
    logging.warning(f'Cannot connect to datalab: {e}')
    datalab_available = False


# Wavelength bins used to bin MUSE NFM multispectral cubes
wvl_bins = np.array([
    478.   , 492.125, 506.25 , 520.375, 534.625, 548.75 , 562.875,
    577.   , 606.   , 619.75 , 633.375, 647.125, 660.875, 674.5  ,
    688.25 , 702.   , 715.625, 729.375, 743.125, 756.75 , 770.5  ,
    784.25 , 797.875, 811.625, 825.375, 839.   , 852.75 , 866.5  ,
    880.125, 893.875, 907.625, 921.25 , 935.
], dtype='float32')

# The reduced telemetry (LGS / IRLOS archive tables, median Cn2 profile) comes with the calibrator bundle of the MUSE_NFM_cailbrator
# resource pack, installed by tiptorch._config on import (see NFM_bundle)

find_closest_λ   = lambda λ, λs: check_framework(λs).argmin(check_framework(λs).abs(λs-λ)).astype('int')
pupil_angle_func = lambda par_ang: (45.0 - par_ang) % 360 # where par_ang is the parallactic angle


default_IRLOS_config = '20x20_SmallScale_500Hz_HighGain'

def time_from_sec_usec(sec, usec):
    return [datetime.datetime.fromtimestamp(ts, tz=datetime.UTC) + datetime.timedelta(microseconds=int(us)) for ts, us in zip(sec, usec)]


def read_secs_usecs(hdul, table_name):
    return hdul[table_name].data['Sec'].astype(np.int32), hdul[table_name].data['USec'].astype(np.int32)


def time_from_str(timestamp_strs):
    if isinstance(timestamp_strs, str):
        return datetime.datetime.strptime(timestamp_strs, '%Y-%m-%dT%H:%M:%S.%f')
    else:
        return [datetime.datetime.strptime(time_str, '%Y-%m-%dT%H:%M:%S.%f') for time_str in timestamp_strs]


UT4_coords = ('24d37min37.36s', '-70d24m14.25s', 2635.43)
UT4_location = EarthLocation.from_geodetic(lat=UT4_coords[0], lon=UT4_coords[1], height=UT4_coords[2]*u.m)

h = 'HIERARCH ESO '
IRLOS_upgrade_date = pd.to_datetime('2021-03-20T00:00:00').tz_localize('UTC')

# To get MUSE cubes:
# http://archive.eso.org/wdb/wdb/cal/data_types/form --> MUSE --> DATACUBE_STD --> num setups --> NFM-AO-N_Blue-IR_SCI1.0

# To get ASM data:
# http://archive.eso.org/cms/eso-data/ambient-conditions/paranal-ambient-query-forms.html


#%%
def MatchRawWithCubes(
        raw_folder:   str | os.PathLike,
        cubes_folder: str | os.PathLike,
        verbose: bool = False
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Creates a matching table between specified raw MUSE files and reduced multispectral cubes.
    Matching happens based on the date of observation.
    '''
    
    raw_folder, cubes_folder = Path(raw_folder), Path(cubes_folder)
    cubes_obs_date_table, raw_obs_date_table = {}, {}

    if verbose: print(f'Scanning the cubes...')
    for file in tqdm(os.listdir(cubes_folder), disable=not verbose):
        if not (cubes_folder / file).is_file():
            continue
        with fits.open(cubes_folder / file) as hdul_cube:
            cubes_obs_date_table[file] = hdul_cube[0].header['DATE-OBS']
    
    if verbose: print(f'Scanning the raw files...')
    for file in tqdm(os.listdir(raw_folder), disable=not verbose):
        if not (raw_folder / file).is_file():
            continue
        with fits.open(raw_folder / file) as hdul_cube:
            raw_obs_date_table[file] = hdul_cube[0].header['DATE-OBS']

    if verbose: print('-'*15)

    df1 = pd.DataFrame(cubes_obs_date_table.items(), columns=['cube', 'date'])
    df2 = pd.DataFrame(raw_obs_date_table.items(),   columns=['raw',  'date'])

    # Convert date to pd format
    df1['date'] = pd.to_datetime(df1['date']).dt.tz_localize('UTC')
    df2['date'] = pd.to_datetime(df2['date']).dt.tz_localize('UTC')

    df1.set_index('date', inplace=True)
    df2.set_index('date', inplace=True)

    # Get the matching entries
    files_matches = pd.merge(df1, df2, left_index=True, right_index=True, how='inner')

    # Get entries that are in df2 (raw files) but not in df1 (cube files)
    in_raw_only = df2[~df2.index.isin(df1.index)].copy()
    in_raw_only.reset_index(inplace=True)

    if verbose:
        print(f"Found {len(files_matches)} matching entries between raw and reduced files")
        print(f"Found {len(in_raw_only)} raw files without corresponding reduced files")
        
    return files_matches, in_raw_only


def GetExposureTimesList(cubes_folder: str | os.PathLike, verbose: bool = False) -> pd.DataFrame:
    """ Creates a table with observation start and exposure times for all cubes in the folder """
    exposure_times = {}
    cubes_folder = Path(cubes_folder)

    if verbose: print(f'Processing {cubes_folder}...')

    for file in tqdm(os.listdir(cubes_folder)):
        if not file.endswith('.fits'):
            continue
        
        with fits.open(cubes_folder / file) as hdul_cube:
            exposure_times[os.path.basename(file)] = (hdul_cube[0].header['DATE-OBS'], hdul_cube[0].header['EXPTIME'])

    df_exptime = pd.DataFrame(exposure_times.items(), columns=['filename', 'obs_time'])

    df_exptime['exposure_start'] = pd.to_datetime(df_exptime['obs_time'].apply(lambda x: x[0]))
    df_exptime['exposure_time'] = df_exptime['obs_time'].apply(lambda x: x[1])
    df_exptime.drop(columns=['obs_time'], inplace=True)
    df_exptime['exposure_end'] = df_exptime['exposure_start'] + pd.to_timedelta(df_exptime['exposure_time'], unit='s')
    df_exptime.drop(columns=['exposure_time'], inplace=True)
    df_exptime.set_index('filename', inplace=True)
    df_exptime['exposure_start'] = df_exptime['exposure_start'].dt.tz_localize('UTC')
    df_exptime['exposure_end']   = df_exptime['exposure_end'].dt.tz_localize('UTC')

    return df_exptime


def check_cached_data(
    cache_path: Optional[Path],
    start_time: datetime.datetime,
    end_time:   datetime.datetime,
    fetch_function: Optional[Callable[[datetime.datetime, datetime.datetime], pd.DataFrame]] = None,
    parse_function: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = lambda x: x,
    time_buffer_before: datetime.timedelta = datetime.timedelta(seconds=30),
    time_buffer_after:  datetime.timedelta = datetime.timedelta(seconds=30),
    cache_csv: Optional[str] = None,
    verbose: bool = False
) -> pd.DataFrame:
    """
    Get data from a cached CSV if available; otherwise fetch, parse, cache, and return.

    Parameters
    ----------
    cache_path : Path or None
        Path to the CSV cache file the fetched data are appended to (None: nothing is written).
    cache_csv : str or None
        CSV text read instead of cache_path when that file does not exist (the tables of the calibrator bundle).
    start_time, end_time : datetime.datetime
        Requested time range.
    fetch_function : Optional[Callable]
        Function to fetch data if not in cache. Accepts (start_time, end_time) and returns a DataFrame.
    parse_function : Optional[Callable]
        Function to parse the fetched data before caching. Defaults to identity.
    time_buffer_before, time_buffer_after : datetime.timedelta
        Buffers added to the requested range when *querying the cache* (not when fetching).
    verbose : bool
        Whether to print status messages.

    Returns
    -------
    pd.DataFrame
        DataFrame containing rows within [start_time - buffer_before, end_time + buffer_after].
        Returns empty DataFrame if nothing available and no fetching done/available.
    """

    def _load_cache(path: Optional[Path]) -> pd.DataFrame:
        if path is not None and path.exists():
            source = path
        elif cache_csv is not None:
            source = StringIO(cache_csv)
        else:
            return pd.DataFrame()
        try:
            df = pd.read_csv(source, index_col=0)
        except Exception:
            # Corrupt or unreadable? Treat as empty.
            return pd.DataFrame()
        if df.empty:
            return df
        df.index = pd.to_datetime(df.index, format="mixed", utc=True)
        df = df.sort_index()
        # Drop duplicate index entries, keep the first (same as your original)
        df = df[~df.index.duplicated(keep='first')]
        return df

    def _save_cache(path: Optional[Path], df: pd.DataFrame) -> None:
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=True)

    # 1) Load cache (or empty)
    cache_df   = _load_cache(cache_path)
    cache_name = cache_path.name if cache_path is not None and cache_path.exists() else 'calibrator bundle' if cache_csv is not None else 'none'

    # 2) Try to satisfy from cache using buffer window
    query_start = start_time - time_buffer_before
    query_end   = end_time   + time_buffer_after

    def _slice(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        return df.loc[(df.index >= query_start) & (df.index <= query_end)]

    result_df = _slice(cache_df)

    if not result_df.empty:
        if verbose:
            print(f"Serving {len(result_df)} rows from cache: {cache_name}")
        return result_df

    # 3) If cache didn’t cover it, fetch (if possible)
    if fetch_function is None:
        if verbose:
            if cache_df.empty:
                print("Cache file not found or empty, and no fetch function provided.")
            else:
                print("Requested range not in cache, and no fetch function provided.")
        return pd.DataFrame()

    if verbose:
        if cache_df.empty and cache_path is not None and not cache_path.exists():
            print(f"Cache file not found. Creating new cache: {cache_path.name}")
        elif cache_df.empty:
            print("Cache is empty. Fetching data...")
        else:
            print("Requested range not in cache. Fetching new data...")

    fetched_df = fetch_function(query_start, query_end)

    if fetched_df.empty:
        if verbose:
            print(f"No data found for requested time range: {start_time} to {end_time}")
        return pd.DataFrame()

    # 4) Parse, merge into cache, dedupe, save
    parsed_df = parse_function(fetched_df) if parse_function else fetched_df

    if not parsed_df.empty:
        merged = pd.concat([cache_df, parsed_df])
        merged.index = pd.to_datetime(merged.index, utc=True)
        merged = merged.sort_index()
        merged = merged[~merged.index.duplicated(keep='first')]
        _save_cache(cache_path, merged)

        if verbose:
            first, last = merged.index[0], merged.index[-1]
            print(f"Successfully fetched and updated cache: {cache_path.name if cache_path is not None else '(in memory)'} ({first} to {last})")

        # 5) Return slice from merged cache
        return _slice(merged)

    # Parsed empty (unlikely)
    if verbose:
        print("Fetched data parsed to empty; nothing to cache/return.")
    return pd.DataFrame()


#%% -------------------------------- IRLOS realm ------------------------------------------------
def FetchIRLOSlogsFromDatalab(timestamp_start, timestamp_end):
    query = (Search(using=es, index='vltlog*')
                .filter('range', **{'@timestamp': {
                    'lt': timestamp_end.strftime('%Y-%m-%dT%H:%M:%S'),
                    'gt': timestamp_start.strftime('%Y-%m-%dT%H:%M:%S'),
                }})
                .filter('term', envname__keyword='wmfsgw')
                .query('match', logtext='IRLOS')
                .sort('-@timestamp')
                .params(preserve_order=True))

    timestamps, logtexts = [], []
    for result in query.scan():
        timestamps.append(result['@timestamp'])
        logtexts.append(result.logtext)

    IRLOS_logs_dict = { timestamp: cmd for timestamp, cmd in zip(timestamps, logtexts) }
    IRLOS_logs_df = pd.DataFrame(IRLOS_logs_dict.items(), columns=['timestamp', 'command'])
    
    IRLOS_logs_df['timestamp'] = IRLOS_logs_df['timestamp'].apply(lambda x: x[:-1] if x[-1] == 'Z' else x)
    IRLOS_logs_df['timestamp'] = pd.to_datetime(IRLOS_logs_df['timestamp']).dt.tz_localize('UTC')
    IRLOS_logs_df.set_index('timestamp', inplace=True)
    IRLOS_logs_df = IRLOS_logs_df.sort_values(by='timestamp')
    IRLOS_logs_df['command'] = IRLOS_logs_df['command'].apply(lambda x: x.split(' ')[-1])
    
    return IRLOS_logs_df


def ParseIRLOSregimes(IRLOS_regimes_df: pd.DataFrame) -> pd.DataFrame:
    '''Reads the timestamped IRLOS regimes list and returns a dataframe with the IRLOS regimes and their timestamps'''
    # Then extract the regimes parameters using the command pattern
    cmd_pattern = r'(?P<window>\d+x\d+)(?:_(?P<scale>(?:Small|Large)Scale))?(?:_(?P<frequency>\d+Hz))?(?:_(?P<gain>\w+Gain))?'
    IRLOS_df = IRLOS_regimes_df['command'].str.extract(cmd_pattern)

    IRLOS_df['window']    = IRLOS_df['window'].apply(lambda x: int(x.split('x')[0]))
    IRLOS_df['frequency'] = IRLOS_df['frequency'].apply(lambda x: int(x[:-2]) if pd.notna(x) else x)
    IRLOS_df['frequency'] = IRLOS_df['frequency'].fillna(200).astype('int')
    IRLOS_df['gain']      = IRLOS_df['gain'].apply(lambda x: 68 if x == 'HighGain' else 1 if x == 'LowGain' else x)
    IRLOS_df['gain']      = IRLOS_df['gain'].fillna(1).astype('int')
    IRLOS_df['scale']     = IRLOS_df['scale'].apply(lambda x: x.replace('Scale','') if pd.notna(x) else x)
    IRLOS_df['scale']     = IRLOS_df['scale'].fillna('Small') # Large scale is rarely used for obs, so it's safe to assume it

    # Set plate scale accounting for the upgrade date
    IRLOS_df['plate scale, [mas/pix]'] = IRLOS_df.apply(
        lambda row: 78  if row.name > IRLOS_upgrade_date and row['scale'] == 'Small' else
                    60  if row['scale'] == 'Small' else
                    314 if row.name > IRLOS_upgrade_date and row['scale'] == 'Large' else
                    242,
        axis=1
    )
    # Set conversion factor based on upgrade date
    IRLOS_df['conversion, [e-/ADU]'] = IRLOS_df.apply(lambda row: 9.8 if row.name > IRLOS_upgrade_date else 3, axis=1)
    # Set read-out noise based on upgrade date
    IRLOS_df['RON, [e-]'] = IRLOS_df.apply(lambda row: 1 if row.name > IRLOS_upgrade_date else 11, axis=1)
    
    return IRLOS_df


def ParseIRLOSlogs(IRLOS_logs_df: pd.DataFrame) -> pd.DataFrame:
    '''Reads the timestamped IRLOS commands list and returns a dataframe with the IRLOS regimes and their timestamps'''
    # Filter entries that match IRLOS regimes patterns and extract components
    regime_pattern = r'(\d+x\d+_SmallScale_\d+Hz_\w+Gain)|(\d+x\d+_\d+Hz_\w+Gain)|(\d+x\d+_SmallScale)'
    # First extract only rows that match the IRLOS regime pattern
    filtered_regimes_df = IRLOS_logs_df[IRLOS_logs_df['command'].str.match(regime_pattern)]
    return ParseIRLOSregimes(filtered_regimes_df)


def FetchLGSslopesFromDatalab(timestamp_start, timestamp_end):
    HO_slopes_RMS_keywords = [f'AOS.LGS{i}.SLOPERMS{coord}' for i,coord in zip([1,1,2,2,3,3,4,4], ['X','Y']*4)]
    try:
        slopes_RMS = []
        for entry in HO_slopes_RMS_keywords:
            slopes_RMS.append(dlt.query_ts('wmfsgw', entry, timestamp_start, timestamp_end))
            
        for j, df in enumerate(slopes_RMS):
            df.rename(columns={'value': HO_slopes_RMS_keywords[j], 'time': 'timestamp'}, inplace=True)
            df.set_index('timestamp', inplace=True)
            
        return pd.concat(slopes_RMS, axis=1)
        
    except Exception as e:
        print(f'No LGS slopes data {e}')
        return pd.DataFrame()


def FetchLGSfluxFromDatalab(timestamp_start, timestamp_end):
    try:
        # [ADU / frame / subaperture] Median flux per subaperture with 0.17 photons/ADU when the camera gain is 100
        LGS_flux = [ dlt.query_ts('wmfsgw', f'AOS.LGS{j}.FLUX', timestamp_start, timestamp_end) for j in range(1,5) ]

        for j, df in enumerate(LGS_flux):
            df.rename(columns={'value': f'LGS{j+1} flux', 'time': 'timestamp'}, inplace=True)
            df.set_index('timestamp', inplace=True)
            
        return pd.concat(LGS_flux, axis=1)
    
    except Exception as e:
        print(f'No LGS flux data {e}')
        return pd.DataFrame()


# Get 2x2 images from the IRLOS cube
def GetIRLOScube(hdul_raw, verbose=False):
    def _get_background_(img, sigma=1):
        bkg = Background2D(img, (5,)*2, filter_size=(3,), bkg_estimator=MedianBackground())

        background = bkg.background
        background_rms = bkg.background_rms

        threshold = sigma * background_rms
        mask = img > (background + threshold)
        
        return background, background_rms, mask
    
    if 'SPARTA_TT_CUBE' in hdul_raw:
        if verbose: print('Found IRLOS cube in the FITS file...')
        IRLOS_cube = hdul_raw['SPARTA_TT_CUBE'].data.transpose(1,2,0)
        
        win_size = IRLOS_cube.shape[0] // 2

        # Removing the frame of zeros around the cube
        quadrant_1 = np.s_[1:win_size-1,  1:win_size-1, ...]
        quadrant_2 = np.s_[1:win_size-1,  win_size+1:win_size*2-1, ...]
        quadrant_3 = np.s_[win_size+1:win_size*2-1, 1:win_size-1, ...]
        quadrant_4 = np.s_[win_size+1:win_size*2-1, win_size+1:win_size*2-1, ...]

        IRLOS_cube_ = np.vstack([
            np.hstack([IRLOS_cube[quadrant_1], IRLOS_cube[quadrant_2]]),
            np.hstack([IRLOS_cube[quadrant_3], IRLOS_cube[quadrant_4]]),
        ])

        background, background_rms, mask = _get_background_(IRLOS_cube_.mean(axis=-1), 1.5)

        mask_edges = np.ones_like(IRLOS_cube_[...,0])
        mask_edges[mask_edges.shape[0]//2,:] = 0
        mask_edges[:,mask_edges.shape[0]//2] = 0
        mask_edges[mask_edges.shape[0]//2+1,:] = 0
        mask_edges[:,mask_edges.shape[0]//2+1] = 0
        mask_edges[0,:]  = 0
        mask_edges[:,0]  = 0
        mask_edges[-1,:] = 0
        mask_edges[:,-1] = 0

        IRLOS_cube_ -= background[..., None]
        IRLOS_cube_ *= mask[..., None] * mask_edges[..., None] # Remove noisy background pixels

        return IRLOS_cube_, win_size # [ADU], [pix]

    else:
        if verbose: print('No IRLOS cubes found')
        return None, None


# Get IR loop parameters
def GetIRLoopData(hdul_raw, exposure_start, exposure_end, verbose=False):
    # Try reading IRLOS info from the header
    if h+'AOS MAIN MODES IRLOS' in hdul_raw[0].header:
        LO_regime = hdul_raw[0].header[h+'AOS MAIN MODES IRLOS']
        if verbose: print(f'Found IRLOS info in FITS header: {LO_regime}')
        regime_df_ = pd.DataFrame({'command': [LO_regime]}, index=[exposure_start])
        IRLOS_record = ParseIRLOSregimes(regime_df_)
    else:
        if verbose: print(f'Not Found IRLOS regime in FITS header, scanning archive')
        # The working copy of the STD folder when building the dataset (the fetches are appended to it), the table of the bundle otherwise
        IRLOS_df = check_cached_data(
            cache_path = archive_cache_path('IRLOS_regimes'),
            cache_csv  = archive_table_csv('IRLOS_regimes'),
            start_time = exposure_start,
            end_time   = exposure_end,
            fetch_function = FetchIRLOSlogsFromDatalab if datalab_available else None,
            parse_function = ParseIRLOSlogs,
            time_buffer_after  = pd.Timedelta(seconds=10),
            time_buffer_before = pd.Timedelta(minutes=120), # Search 2 hours before the exposure to see if IRLOS config was changed before OB
            verbose=verbose
        )
        if IRLOS_df.empty:
            IRLOS_record = None
        else:
            # Selecting the reguime which was set the last before the exposure started
            IRLOS_df_before_exposure = IRLOS_df[IRLOS_df.index <= exposure_start]

            if IRLOS_df_before_exposure.empty:
                print("Warning: No IRLOS configuration found before the exposure start time")
                IRLOS_record = None
            else:
                closest_timestamp = IRLOS_df_before_exposure.index[np.argmin(np.abs(IRLOS_df_before_exposure.index - exposure_start))]
                IRLOS_record = pd.DataFrame(IRLOS_df.loc[closest_timestamp]).T
              
    if IRLOS_record is None:
        print('No IRLOS information found. Setting to a default IRLOS regime')
        IRLOS_record = ParseIRLOSregimes(pd.DataFrame({'command': default_IRLOS_config}, index=[exposure_start]))

    return IRLOS_record


def GetIRLOSphotons(flux_ADU, LO_gain, LO_freq, convert_factor): #, [ADU], [1], [Hz], [e-/ADU]
    """ Computes the number of photons corresponding to mesured ADUs at M1 level"""
    QE = 1.0 # [photons/e-]
    transmission = 0.4 # [1]
    M1_area = (8-1.12)**2 * np.pi / 4 # [m^2]
    return flux_ADU / QE * convert_factor / LO_gain * LO_freq / M1_area * transmission # [photons/s/m^2]


def GetIRLOSdata(hdul_raw, hdul_cube, exposure_start, exposure_end, IRLOS_cube, verbose=False):
    # Read NGS loop parameters
    IRLOS_data_df = GetIRLoopData(hdul_raw, exposure_start, exposure_end, verbose)
    # Read NGS flux values
    try:
        # [ADU/frame/sub aperture] * 4 sub apertures if 2x2 mode
        IRLOS_flux_ADU_h = sum([hdul_cube[0].header[f'{h}AOS NGS{i+1} FLUX'] for i in range(4)]) * 4 # [ADU/frame]
        IRLOS_data_df['ADUs (header)'] = IRLOS_flux_ADU_h

        LO_gain    = IRLOS_data_df['gain'].item()
        LO_freq    = IRLOS_data_df['frequency'].item()
        conversion = IRLOS_data_df['conversion, [e-/ADU]'].item()

        IRLOS_flux = GetIRLOSphotons(IRLOS_flux_ADU_h, LO_gain, LO_freq, conversion) # [photons/s/m^2]
        IRLOS_data_df['IRLOS photons, [photons/s/m^2]'] = np.round(IRLOS_flux).astype('uint64')
        IRLOS_data_df['NGS mag (from ph.)'] = GetJmag(IRLOS_data_df.iloc[0]['IRLOS photons, [photons/s/m^2]'])

    except KeyError:
        IRLOS_data_df['ADUs (header)'] = None
        IRLOS_data_df['IRLOS photons, [photons/s/m^2]'] = None
        IRLOS_data_df['NGS mag (from ph.)'] = None

    if IRLOS_cube is not None:
        IRLOS_flux_ADU_cube = IRLOS_cube.mean(axis=0).sum() # [ADU/frame]
        IRLOS_data_df['ADUs (from 2x2)'] = IRLOS_flux_ADU_cube
        IRLOS_flux_cube = GetIRLOSphotons(IRLOS_flux_ADU_cube, LO_gain, LO_freq, conversion) # [photons/s/m^2]
        IRLOS_data_df['IRLOS photons (cube), [photons/s/m^2]'] = IRLOS_flux_cube
        IRLOS_data_df['NGS mag (from 2x2)'] = GetJmag(IRLOS_flux_cube)
    else:
        IRLOS_data_df['ADUs (from 2x2)'] = None
        IRLOS_data_df['NGS mag (from 2x2)'] = None
        IRLOS_data_df['IRLOS photons (cube), [photons/s/m^2]'] = None

    if f'{h}SEQ NGS MAG' in hdul_cube[0].header:
        IRLOS_data_df['NGS mag (header)'] = hdul_cube[0].header[f'{h}SEQ NGS MAG']
    else:
        IRLOS_data_df['NGS mag (header)'] = None

    return IRLOS_data_df


# ------------------------ LGS realm ------------------------------------------------
def ComputeLGSphotons(flux_LGS, HO_gain):
    conversion_factor = 18 # [e-/ADU]
    GALACSI_transmission = 0.31 #(with VLT) / 0.46 (without VLT), different from IRLOS!
    HO_rate = 1000 # [Hz]
    detector_DIT = (1-0.01982)*1e-3 # [s], 0.01982 [ms] for the frame transfer
    QE = 0.9 # [e-/photons]
    # Gain should always = 100 # Laser WFS gain
    num_subapertures = 1240
    M1_area = (8**2 - 1.12**2) * np.pi / 4 # [m^2]

    return flux_LGS * conversion_factor * num_subapertures  \
        / HO_gain / detector_DIT / QE / GALACSI_transmission \
        * HO_rate / M1_area # [photons/m^2/s]


def GetLGSdata(hdul_cube, exposure_start, exposure_end, fill_missing=False, verbose=False):
    # AOS LGSi FLUX: [ADU] Median flux in subapertures /
    # Median of the LGS{i} flux in all subapertures with 0.17 photons/ADU when the camera gain is 100.
    
    # Read/fetch dataset with the LGS WFSs data: the working copies of the STD folder when building the dataset (the fetches are appended
    # to them), the tables of the calibrator bundle otherwise
    LGS_flux_df = check_cached_data(
        cache_path = archive_cache_path('LGS_flux'),
        cache_csv  = archive_table_csv('LGS_flux'),
        start_time = exposure_start,
        end_time   = exposure_end,
        fetch_function = FetchLGSfluxFromDatalab if datalab_available else None,
        time_buffer_after  = pd.Timedelta(minutes=1),
        time_buffer_before = pd.Timedelta(minutes=1),
        verbose=verbose
    )
    
    LGS_slopes_df = check_cached_data(
        cache_path = archive_cache_path('LGS_slopes'),
        cache_csv  = archive_table_csv('LGS_slopes'),
        start_time = exposure_start,
        end_time   = exposure_end,
        fetch_function = FetchLGSslopesFromDatalab if datalab_available else None,
        time_buffer_after  = pd.Timedelta(minutes=1),
        time_buffer_before = pd.Timedelta(minutes=1),
        verbose=verbose
    )

    # Select the relevant LGS data
    LGS_flux_df.rename(columns = { f'LGS{i} flux': f'LGS{i} flux, [ADU/frame]' for i in range(1,5) }, inplace=True)

    if LGS_flux_df.empty:
        if verbose: print('No LGS flux data found. ', end='')
        # Create at least something if there is no data
        LGS_flux_df = {'time': exposure_start}
  
        if fill_missing:
            if verbose: print('Filling with median guess...')
            flux_median  = 880.0
            works_default_flag = True
        else:
            if verbose: print('Skipping...')
            flux_median  = None
            works_default_flag = None
    
        for i in range(1,5):
            LGS_flux_df[f'LGS{i} flux, [ADU/frame]'] = flux_median  
            LGS_flux_df[f'LGS{i} works'] = works_default_flag
            
        LGS_flux_df = pd.DataFrame(LGS_flux_df, index=[-1])
        LGS_flux_df.set_index('time', inplace=True)
    # else:  
    #     LGS_flux_df.index = pd.to_datetime(LGS_flux_df.index).tz_convert('UTC')

    # Compute LGS photons
    HO_gains = np.array([hdul_cube[0].header.get(h+'AOS LGS'+str(i+1)+' DET GAIN', 100) for i in range(4)]) # must be the same value for all LGSs
    
    for i in range(1,5):
        LGS_flux_df.loc[:,f'LGS{i} photons, [photons/m^2/s]'] = ComputeLGSphotons(LGS_flux_df[f'LGS{i} flux, [ADU/frame]'], HO_gains[i-1]).round().astype('uint64')

    # Correct laser shutter state based on the data from the cube header
    for i in range(1,5):
        if f'{h}LGS{i} LASR{i} SHUT STATE' in hdul_cube[0].header:
            LGS_flux_df.loc[:,f'LGS{i} works'] = hdul_cube[0].header[f'{h}LGS{i} LASR{i} SHUT STATE'] == 0
        else:
            LGS_flux_df.loc[:,f'LGS{i} works'] = False

    # [pix] slopes RMS / Median of the Y slopes std dev measured in LGS WFSi subap (0.83 arcsec/pixel).
    if LGS_slopes_df.empty:
        if verbose: print('No LGS WFS slopes data found. ', end='')
        # Create at least something if there is no data
        LGS_slopes_df = {'time': exposure_start}
        
        if fill_missing:
            if verbose: print('Filling with median guess...')
            slopes_filler = 0.22
        else:
            if verbose: print('Skipping...')
            slopes_filler = None
        
        for i in range(1,5):
            LGS_slopes_df[f'AOS.LGS{i}.SLOPERMSY'] = slopes_filler
            LGS_slopes_df[f'AOS.LGS{i}.SLOPERMSX'] = slopes_filler

        LGS_slopes_df = pd.DataFrame(LGS_slopes_df, index=[-1])
        LGS_slopes_df.set_index('time', inplace=True)
    # else:
    #     LGS_slopes_df.index = pd.to_datetime(LGS_slopes_df.index).tz_convert('UTC')

    return pd.concat([LGS_flux_df, LGS_slopes_df], axis=1)


def GetSpectrum(data, point, radius=1, mask_type='square', debug_show_ROI=False):
    """
    Extract spectral data from a 3D data cube at a specified point within a given radius, using either a square or circular mask.

    Parameters:
    -----------
    data : ndarray, torch.Tensor, CuPy array
        The 3D data cube with shape (wavelength, y, x)
    point : list, tuple, ndarray, pd.Series, torch.Tensor, CuPy array
        The (x, y) coordinates of the point
    radius : int, default=1
        Radius of the region around the point.
        For mask_type='square', selects a square ROI.
        For mask_type='circle', selects pixels inside a circular mask.
    mask_type : {'square', 'circle'}, default='square'
        Shape of the averaging region.
    debug_show_ROI : bool, default=False
        If True, displays the ROI used for calculation

    Returns:
    --------
    1D array of spectral data (same type as data input)
    """
    # Convert point to NumPy array
    if isinstance(point, (list, tuple)):
        point = np.array(point)

    elif isinstance(point, pd.Series):
        point = point.to_numpy()

    elif torch.is_tensor(point):
        point = point.cpu().numpy()

    elif hasattr(point, 'get'):  # CuPy array
        point = point.get()

    elif not isinstance(point, np.ndarray):
        raise TypeError(f'Unsupported point type: {type(point).__name__}')

    if mask_type not in ('square', 'circle'):
        raise ValueError("mask_type must be either 'square' or 'circle'")

    x, y = point[:2].astype(int)

    if radius == 0:
        return data[:, y, x]

    y_min = max(0, y - radius)
    x_min = max(0, x - radius)
    y_max = min(data.shape[1], y + radius + 1)
    x_max = min(data.shape[2], x + radius + 1)

    # Handle square exactly as before
    if mask_type == 'square':
        if torch.is_tensor(data):
            ROI = data[:, y_min:y_max, x_min:x_max]
            if debug_show_ROI:
                plt.imshow(torch.nansum(ROI, dim=0).cpu().numpy(), origin='lower')
                plt.show()
            return torch.nanmean(ROI, dim=(-2, -1))

        else:  # NumPy or CuPy array
            array_module = check_framework(data)
            ROI = data[:, y_min:y_max, x_min:x_max]
            if debug_show_ROI:
                plt.imshow(array_module.nansum(ROI, axis=0), origin='lower')
                plt.show()
            return array_module.nanmean(ROI, axis=(-2, -1))

    # Circular mask
    yy, xx = np.meshgrid(np.arange(y_min, y_max)-y, np.arange(x_min, x_max)-x, indexing='ij')
    mask_np = (xx**2 + yy**2) < radius**2

    if torch.is_tensor(data):
        ROI = data[:, y_min:y_max, x_min:x_max]

        mask = torch.as_tensor(mask_np, dtype=torch.bool, device=ROI.device)
        masked_ROI = torch.where(mask.unsqueeze(0), ROI, torch.tensor(float('nan'), device=ROI.device, dtype=ROI.dtype))

        if debug_show_ROI:
            plt.imshow(torch.nansum(masked_ROI, dim=0).cpu().numpy(), origin='lower')
            plt.show()

        return torch.nanmean(masked_ROI, dim=(-2, -1))

    else:  # NumPy or CuPy array
        array_module = check_framework(data)
        ROI = data[:, y_min:y_max, x_min:x_max]

        if array_module.__name__ == 'cupy':
            mask = array_module.asarray(mask_np)
        else:
            mask = mask_np

        masked_ROI = array_module.where(mask[None, :, :], ROI, array_module.nan)

        if debug_show_ROI:
            plt.imshow(array_module.nansum(masked_ROI, axis=0), origin='lower')
            plt.show()

        return array_module.nanmean(masked_ROI, axis=(-2, -1))
    

# ----------------------------------------------------------------------------------------------------------------------------------------------
# Spectral quality control of bright pixels. Shared by tools/observations.py (MUSEObservation: on-sky fields with many sources) and the
# STD-star dataset tools in datasets/MUSE_STD_dataset/ (one star per cube).
# ----------------------------------------------------------------------------------------------------------------------------------------------
NA_GAP_SLICES = (824, 1041) # full-spectrum slice indices [start, end) of the Na-notch filter region of MUSE NFM cubes

# Defaults of detect_bad_voxels(), the field-wide bad-voxel mask of MUSE NFM cubes
BAD_VOXEL_DEFAULTS = {
    'stat_ratio':       10.0, # stage 1:  STAT sigma above this multiple of the normal sigma (channel median or local 5x5 median, the larger)
    'z_threshold':       8.0, # stage 2a: significance of a spatially and spectrally isolated delta (and of a spike on a bright pixel)
    'flicker_min_flux': 150., # stage 2b: flux level [DATA units] above which a pixel is tested for flicker
    'flicker_drop':      0.3, # stage 2b: relative drop of the pixel / neighbours ratio below its upper envelope
    'flicker_z':         5.0, # stage 2b: significance of the corresponding flux deficit
    'flicker_quantile':  0.9, # stage 2b: quantile which defines the upper envelope ...
    'flicker_window':     50, # ... and the half-width of its running window [channels]
    'block_size':         96, # channels processed at once
}


def heal_and_smooth_spectrum(data, gap=NA_GAP_SLICES, pool_kernel=16, smooth_kernel=10):
    """
    Heal the Na-notch gap, bin and smooth sequential spectral data.

    Args:
        data (Tensor): Spectral data, shape [N_src, N_wvl] or [N_wvl].
        gap (tuple): (start, end) slice indices of the gap to heal by linear interpolation.
        pool_kernel (int): Kernel size for max pooling (binning).
        smooth_kernel (int): Kernel size for average pooling (smoothing).

    Returns:
        healed (Tensor): Healed spectrum, shape [N_src, N_wvl] or [N_wvl].
        pooled (Tensor): Binned spectrum, shape [N_src, N_wvl//pool_kernel] or [N_wvl//pool_kernel].
        smoothed (Tensor): Smoothed binned spectrum, same shape as pooled.
    """
    gap_start, gap_end = gap
    squeeze = data.ndim == 1
    if squeeze:
        data = data.unsqueeze(0)

    # Linearly interpolate the gap region for each source
    healed = data.clone()
    v0 = data[:, gap_start-1]
    v1 = data[:, gap_end]
    healed[:, gap_start:gap_end] = torch.stack([torch.linspace(v0[i], v1[i], gap_end - gap_start) for i in range(v0.shape[0])], dim=0)

    # Pool the healed spectrum using max pooling to reduce noise and remove the flux jumps due to noise or over exposure
    pooled = torch.nn.functional.max_pool1d(healed.unsqueeze(1), kernel_size=pool_kernel, stride=pool_kernel, padding=0).squeeze(1)

    # Smooth for further stability
    smoothed = torch.nn.functional.avg_pool1d(
        torch.nn.functional.pad(pooled.unsqueeze(1), (smooth_kernel // 2, smooth_kernel // 2), mode='replicate'),
        kernel_size=smooth_kernel,
        stride=1
    ).squeeze(1)

    if squeeze:
        return healed.squeeze(0), pooled.squeeze(0), smoothed.squeeze(0)

    return healed, pooled, smoothed


def approx_peak_SNR(peaks, ROIs, roi_coords=None, source_table=None, border=3, src_mask=None):
    """
    Compute SNR per spectral slice for each source from the ROI border noise, masking out other sources within the ROI.

    Args:
        peaks        (Tensor): Peak flux per spectral slice, shape [N_src, N_wvl].
        ROIs         (Tensor): ROI image cubes, shape [N_src, N_wvl, H, W].
        roi_coords   (list):   ROI coordinates ((y_min, y_max), (x_min, x_max)) per source, as returned by extract_ROIs.
                               With source_table, they are used to exclude other sources from the noise estimate. None: no exclusion.
        source_table (DataFrame): Source table with x_peak and y_peak positions. None: no exclusion.
        border       (int):    Width (in pixels) of the ROI border used to estimate the background noise.
        src_mask     (Tensor): Optional boolean mask [N_src, N_src] where True means the source is excluded from masking. If None, diagonal mask.

    Returns:
        snr (Tensor): SNR per spectral slice, shape [N_src, N_wvl]. Slices where the background std is zero are set to NaN.
    """
    H, W  = ROIs.shape[-2], ROIs.shape[-1]
    N_src = ROIs.shape[0]

    if src_mask is None:
        src_mask = torch.eye(N_src, dtype=torch.bool, device=ROIs.device)

    # Build a boolean border mask (True = background pixel)
    mask = torch.ones(H, W, dtype=torch.bool, device=ROIs.device)
    mask[border:H-border, border:W-border] = False

    # Initialize background mask for each source: [N_src, H, W]
    bg_mask = mask.unsqueeze(0).expand(N_src, -1, -1).clone()

    if roi_coords is not None and source_table is not None:
        yy, xx = torch.meshgrid(torch.arange(H, device=ROIs.device), torch.arange(W, device=ROIs.device), indexing='ij')

        # Pre-compute ROI boundaries
        roi_boundaries = []
        for i in range(N_src):
            y_range, x_range = roi_coords[i]
            roi_boundaries.append((y_range[0], y_range[1], x_range[0], x_range[1]))

        # Mask out other sources that appear within each ROI
        for i in range(N_src):
            y_min, y_max, x_min, x_max = roi_boundaries[i]
            # Check which other sources fall within this ROI
            for j in range(N_src):
                if i != j and src_mask[i, j]:
                    src_j_x = source_table['x_peak'].iloc[j]
                    src_j_y = source_table['y_peak'].iloc[j]

                    # Check if source j is within ROI i's boundaries
                    if (x_min <= src_j_x < x_max and y_min <= src_j_y < y_max):
                        src_j_x_roi = int(src_j_x - x_min)
                        src_j_y_roi = int(src_j_y - y_min)
                        r2_j = (xx - src_j_x_roi)**2 + (yy - src_j_y_roi)**2
                        bg_mask[i] = bg_mask[i] & (~ (r2_j <= 4.0))

    # Gather background pixels and compute SNR
    bg_mask_expanded = bg_mask.unsqueeze(1).expand(-1, ROIs.shape[1], -1, -1)
    bg_pixels = ROIs[bg_mask_expanded].view(N_src, ROIs.shape[1], -1)
    bg_std = bg_pixels.std(dim=-1)

    snr = peaks / bg_std
    snr = snr.masked_fill(bg_std == 0, float('nan'))
    return snr


def detect_flickering_peaks(
    ROIs,
    centers,
    overexposure_threshold = 1500,
    low_SNR_threshold = 25,
    roi_coords = None,
    source_table = None,
    border = 3,
    gap = NA_GAP_SLICES,
    pool_kernel = 16,
    smooth_kernel = 10,
    return_diagnostics = False
):
    """
    Detect bright central pixels which appear to flicker across spectral slices (charge overflow of over-exposed pixels, cosmic rays).

    For each source, the ratio of the mean of the 8 pixels around the peak to the peak itself is tracked along the spectrum. A slice
    is flagged as anomalous when (1) the smoothed peak flux is in the over-exposed regime, (2) the centered ring/peak ratio exceeds an
    adaptive (per-source) quantile threshold and (3) the slice is in the good-SNR region outside the Na gap.

    Args:
        ROIs    (Tensor): ROI cubes around the sources, shape [N_src, N_wvl, H, W] (full spectral resolution).
        centers (Tensor): (y, x) ROI-local coordinates of the peak pixel per source, shape [N_src, 2] (int).
        overexposure_threshold (float): smoothed peak flux above which a slice counts as over-exposed (DATA units).
        low_SNR_threshold (float): smoothed peak SNR below which a slice counts as low-SNR.
        roi_coords, source_table: forwarded to approx_peak_SNR to exclude the other sources from the noise estimate (optional).
        border (int): ROI border width used for the noise estimate.
        gap (tuple): (start, end) slice indices of the Na-notch region, always masked.
        pool_kernel, smooth_kernel (int): binning / smoothing of the peak and SNR spectra (see heal_and_smooth_spectrum).
        return_diagnostics (bool): also return a dict with the centered ring/peak ratio, the thresholds and the smoothed spectra.

    Returns:
        anomalous_slices, overexposure_mask, low_SNR_mask, Na_mask: boolean tensors [N_src, N_wvl] (+ diagnostics dict if requested).
    """
    N_src, N_wvl = ROIs.shape[0], ROIs.shape[1]
    cps = torch.as_tensor(centers, dtype=torch.long)

    # Extract peak values for each source
    peaks = ROIs[torch.arange(N_src), :, cps[:,0], cps[:,1]]  # [N_src, N_wvl]

    SNR = approx_peak_SNR(peaks, ROIs, roi_coords, source_table, border=border)  # [N_src, N_wvl]

    _, _, peaks_smooth = heal_and_smooth_spectrum(peaks, gap=gap, pool_kernel=pool_kernel, smooth_kernel=smooth_kernel)
    _, _, SNR_smooth   = heal_and_smooth_spectrum(SNR,   gap=gap, pool_kernel=pool_kernel, smooth_kernel=smooth_kernel)

    overexposure_mask = peaks_smooth > overexposure_threshold
    low_SNR_mask = SNR_smooth < low_SNR_threshold

    # Scale masks to match the original shape
    overexposure_mask_full = torch.nn.functional.interpolate(overexposure_mask.unsqueeze(1).float(), size=N_wvl, mode='nearest').squeeze(1).bool()
    low_SNR_mask_full      = torch.nn.functional.interpolate(low_SNR_mask.unsqueeze(1).float(), size=N_wvl, mode='nearest').squeeze(1).bool()

    # Mask the Na-filter region
    Na_mask_full = torch.zeros_like(peaks, dtype=torch.bool)
    Na_mask_full[:, gap[0]:gap[1]] = True

    # Compute good IDs per source (not globally)
    good_SNR_ids_per_src = []
    for i in range(N_src):
        good_ids = torch.where(~low_SNR_mask_full[i] & ~Na_mask_full[i])[0].sort().values
        good_SNR_ids_per_src.append(good_ids)

    # "Ring" is a region around the central pixel. If the central pixel is overexposed, the ring will dominate
    ring = torch.stack([ROIs[i, :, cps[i,0]-1:cps[i,0]+2, cps[i,1]-1:cps[i,1]+2] for i in range(N_src)])  # [N_src, N_wvl, 3, 3]
    ring[..., 1, 1] = 0.0
    ring_mean = ring.sum(dim=(-2, -1)) / 8.0  # [N_src, N_wvl]

    # Compute ring-to-peak ratio
    ratio = ring_mean.clamp(min=1e-12) / peaks
    ratio = ratio.nan_to_num(nan=2.0, posinf=2.0, neginf=2.0)

    # Sources with (almost) no good-SNR slices (faint sources, entirely below low_SNR_threshold) have no baseline to center on and no
    # distribution to take quantiles of: they get no adaptive threshold and no anomalous slices (their slices are masked as low-SNR anyway)
    min_good_slices = 2
    has_baseline = torch.tensor([good_SNR_ids_per_src[i].numel() >= min_good_slices for i in range(N_src)], dtype=torch.bool)

    # Center ratio by subtracting the baseline median (per source)
    baseline = torch.stack([
        ratio[i, good_SNR_ids_per_src[i]].median() if has_baseline[i] else ratio.new_zeros(()) for i in range(N_src)
    ]).unsqueeze(1)
    ratio_centered = ratio - baseline

    # Adaptive threshold per source
    Ps = torch.arange(50, 100, 1)
    quantiles = (Ps.float() / 100.0).to(ratio.device)

    best_pct    = torch.full((N_src,), float('nan'))
    thresh_vals = torch.full((N_src,), float('inf'), dtype=ratio.dtype, device=ratio.device) # +inf: no slice can exceed the threshold

    for i in range(N_src):
        if not has_baseline[i]:
            continue
        samples  = ratio_centered[i, good_SNR_ids_per_src[i]]
        threshs  = torch.quantile(samples, quantiles)  # [len(Ps)]
        d_threshs = threshs.diff().abs()
        best_pct[i]    = Ps[1:][d_threshs.argmax().item()] / 100.0
        thresh_vals[i] = torch.quantile(samples, best_pct[i].item())

    # Flag slices with potential overexposure. A slice is flagged as bad only if it:
    # 1. In the overexposed region
    # 2. It exceeds the adaptive threshold for peak to non-peak ratio
    # 3. It's in the good SNR region, so it must be an overexposure then
    anomalous_slices = torch.zeros_like(ratio, dtype=torch.bool)
    for i in range(N_src):
        in_overexposure = overexposure_mask_full[i]
        in_good_region = torch.isin(torch.arange(N_wvl, device=ratio.device), good_SNR_ids_per_src[i])
        exceeds_threshold = ratio_centered[i] > thresh_vals[i]
        anomalous_slices[i] = in_overexposure & exceeds_threshold & in_good_region

    if return_diagnostics:
        diagnostics = {
            'peaks': peaks, 'ring_mean': ring_mean, 'SNR': SNR, 'peaks_smooth': peaks_smooth, 'SNR_smooth': SNR_smooth,
            'ratio_centered': ratio_centered, 'thresholds': thresh_vals, 'best_pct': best_pct, 'good_ids': good_SNR_ids_per_src,
        }
        return anomalous_slices, overexposure_mask_full, low_SNR_mask_full, Na_mask_full, diagnostics

    return anomalous_slices, overexposure_mask_full, low_SNR_mask_full, Na_mask_full


def spectral_outlier_scores(
    spectra,
    variance,
    half_window = 11,
    exclude_radius = 1,
    support_z_threshold = 2.0,
    variance_floor = 0.0,
    variance_scale = 1.0
):
    """
    Spectral scores of narrow (hot-pixel-like) features in pixel spectra: the spectral part of MUSEObservation.FilterHotPixels.

    For each spectrum, a leave-one-out running median (excluding the candidate channel and `exclude_radius` neighbours on each side)
    is the baseline; the positive residual is whitened with the variance, the three-point spectral curvature is variance-normalized,
    and the spectral support / compactness of the residual are measured in the window.

    Args:
        spectra  (Tensor): [N_position, N_wvl] pixel spectra (DATA units).
        variance (Tensor): [N_position, N_wvl] per-voxel variance (the MUSE STAT cube), same units squared.
        half_window (int): channels on each side used for the baseline and the support measurement.
        exclude_radius (int): channels around the candidate excluded from its baseline.
        support_z_threshold (float): z above which a channel counts towards the spectral support.
        variance_floor: additional empirical standard-deviation floor (scalar or broadcastable), DATA units.
        variance_scale (float): multiplicative correction of the pipeline standard deviations.

    Returns:
        dict with 'baseline', 'residual', 'z_residual', 'z_curvature', 'support' (int), 'compactness', all [N_position, N_wvl],
        and 'valid_range' [N_wvl] (False in the first/last half_window channels, where the baseline is padded).
    """
    if half_window < 2:
        raise ValueError("half_window must be at least 2.")
    if exclude_radius < 0 or exclude_radius >= half_window:
        raise ValueError("exclude_radius must satisfy 0 <= exclude_radius < half_window.")
    if variance_scale <= 0:
        raise ValueError("variance_scale must be positive.")

    n_wvl = spectra.shape[-1]
    if n_wvl <= 2 * half_window:
        raise ValueError(f"The spectra must contain more than {2 * half_window} wavelength channels for the requested window.")

    # [N_position, N_wavelength, 2*m+1]. Replicate padding is used only to keep array shapes simple.
    # Candidates in the first/last m channels are marked invalid in 'valid_range'.
    m = half_window
    spectra_padded = F.pad(spectra.unsqueeze(1), (m, m), mode="replicate").squeeze(1)
    windows = spectra_padded.unfold(dimension=1, size=2 * m + 1, step=1)
    offsets = torch.arange(-m, m + 1)
    baseline_neighbors = offsets.abs() > exclude_radius
    baseline = torch.quantile(windows[..., baseline_neighbors], 0.5, dim=-1)
    residual = spectra - baseline

    try:
        floor = torch.as_tensor(variance_floor, dtype=variance.dtype)
        effective_variance = variance_scale ** 2 * variance + floor.square()
    except RuntimeError as exc:
        raise ValueError(f"variance_floor must be scalar or broadcastable to {tuple(variance.shape)}.") from exc

    sigma       = torch.sqrt(effective_variance.clamp_min(0))
    z_residual  = torch.full_like(residual, torch.nan)
    valid_sigma = torch.isfinite(sigma) & (sigma > 0)
    z_residual[valid_sigma] = residual[valid_sigma] / sigma[valid_sigma]

    curvature_z = torch.full_like(spectra, torch.nan)
    curvature = 2.0 * spectra[:, 1:-1] - spectra[:, :-2] - spectra[:, 2:]
    curvature_variance = (
        4.0 * effective_variance[:, 1:-1]
        + effective_variance[:, :-2]
        + effective_variance[:, 2:]
    )
    curvature_sigma = torch.sqrt(curvature_variance.clamp_min(0))
    valid_curvature = torch.isfinite(curvature_sigma) & (curvature_sigma > 0)
    curvature_values = torch.full_like(curvature, torch.nan)
    curvature_values[valid_curvature] = ( curvature[valid_curvature] / curvature_sigma[valid_curvature] )
    curvature_z[:, 1:-1] = curvature_values

    support_kernel = torch.ones(1, 1, 2 * m + 1, dtype=spectra.dtype, device=spectra.device)
    spectral_support = F.conv1d(
        (z_residual > support_z_threshold).to(spectra.dtype).unsqueeze(1),
        support_kernel,
        padding=m,
    ).squeeze(1).to(torch.int64)

    residual_positive = residual.clamp_min(0)
    positive_sum = F.conv1d(residual_positive.unsqueeze(1), support_kernel, padding=m).squeeze(1)

    spectral_compactness = torch.zeros_like(residual)
    has_positive_support = positive_sum > 0
    spectral_compactness[has_positive_support] = residual_positive[has_positive_support] / positive_sum[has_positive_support]

    valid_spectral_range = torch.zeros(n_wvl, dtype=torch.bool)
    valid_spectral_range[m:n_wvl-m] = True

    return {
        'baseline':    baseline,
        'residual':    residual,
        'z_residual':  z_residual,
        'z_curvature': curvature_z,
        'support':     spectral_support,
        'compactness': spectral_compactness,
        'valid_range': valid_spectral_range,
    }


def peak_variability_excess(cube_binned, std_binned, n_slices, center=None, search_radius=3):
    """
    Spectral-variability excess of the peak pixel from the binned STD-star cache (no full cube needed).

    The cache stores, per spectral bin, the sum over the slices ('cube') and their standard deviation ('std'). The coefficient of
    variation (std / mean per slice) of a well-behaved PSF is set by the spectrum and the chromatic PSF change and is therefore nearly
    the same for the peak pixel and its neighbours; a peak pixel that flickers between slices stands out as an excess.

    Args:
        cube_binned (ndarray): [N_bins, H, W] sum over the slices of each bin.
        std_binned  (ndarray): [N_bins, H, W] standard deviation over the slices of each bin.
        n_slices    (ndarray): [N_bins] number of slices in each bin.
        center (tuple): (y, x) around which the peak is searched; None: image centre.
        search_radius (int): half-size of the search box for the peak.

    Returns:
        dict with 'cv_peak', 'cv_ring' (median over the 8 neighbours), 'excess' = cv_peak / cv_ring, 'peak_y', 'peak_x': all [N_bins].
    """
    cube_binned = np.asarray(cube_binned, dtype=float)
    std_binned  = np.asarray(std_binned,  dtype=float)
    n_slices    = np.asarray(n_slices,    dtype=float).reshape(-1, 1, 1)
    N_bins, H, W = cube_binned.shape
    cy, cx = (H // 2, W // 2) if center is None else center

    mean = cube_binned / n_slices
    cv   = std_binned / np.abs(mean).clip(1e-12)

    r = search_radius
    crop = mean[:, cy-r:cy+r+1, cx-r:cx+r+1].reshape(N_bins, -1)
    iy, ix = np.unravel_index(crop.argmax(-1), (2*r+1, 2*r+1))
    iy, ix = iy + cy - r, ix + cx - r

    cv_peak = cv[np.arange(N_bins), iy, ix]
    cv_ring = np.median(np.stack([cv[np.arange(N_bins), iy + dy, ix + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)], -1), -1)

    return {'cv_peak': cv_peak, 'cv_ring': cv_ring, 'excess': cv_peak / cv_ring.clip(1e-12), 'peak_y': iy, 'peak_x': ix}



def _nanmedian_exact(x, min_count=1):
    """ NaN-aware median over the last dimension. Unlike torch.nanmedian, it averages the two middle values of an even sample.
        NaN where fewer than `min_count` values are finite. """
    finite = torch.isfinite(x)
    n = finite.sum(dim=-1)
    ordered = torch.where(finite, x, torch.full_like(x, float('inf'))).sort(dim=-1).values
    lower = ordered.gather(-1, ((n - 1).clamp_min(0) // 2).unsqueeze(-1)).squeeze(-1)
    upper = ordered.gather(-1, (n // 2).clamp_max(x.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
    return torch.where(n >= max(min_count, 1), 0.5 * (lower + upper), torch.full_like(lower, float('nan')))


def _robust_sigma(x):
    """ [C, ...] -> [C]: 1.4826 x the median absolute deviation over the trailing dimensions, NaN-aware. """
    flat = x.reshape(x.shape[0], -1)
    return 1.4826 * (flat - flat.nanmedian(dim=1).values[:, None]).abs().nanmedian(dim=1).values


def _spatial_offsets(radius, device):
    """ (dy, dx) of the spatial neighbours within `radius`, the pixel itself excluded: two [(2r+1)^2 - 1] tensors. """
    r = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(r, r, indexing='ij')
    keep = (dy != 0) | (dx != 0)
    return dy[keep], dx[keep]


def _neighbours(x, radius=1):
    """ [C, H, W] -> [C, H, W, (2r+1)^2 - 1]: the spatial neighbours of every pixel (NaN outside the image). """
    H, W = x.shape[-2:]
    padded = F.pad(x, (radius,) * 4, value=float('nan'))
    dy, dx = _spatial_offsets(radius, 'cpu')
    return torch.stack([padded[:, radius+a : radius+a+H, radius+b : radius+b+W] for a, b in zip(dy.tolist(), dx.tolist())], dim=-1)


def _neighbours_at(x, c, y, x_, radius=1):
    """ The spatial neighbours of the voxels (c, y, x_) of a [C, H, W] block only: [N, (2r+1)^2 - 1], NaN outside the image. """
    dy, dx = _spatial_offsets(radius, x.device)
    padded = F.pad(x, (radius,) * 4, value=float('nan'))
    return padded[c[:, None], y[:, None] + radius + dy[None], x_[:, None] + radius + dx[None]]


def _running_quantile(x, half_window, q, rows=128):
    """ [N, L] -> [N, L]: NaN-aware quantile `q` in a running window of +-half_window samples along the last dimension. """
    windows = F.pad(x[:, None], (half_window, half_window), value=float('nan'))[:, 0].unfold(1, 2 * half_window + 1, 1)
    out = torch.empty_like(x)
    for i in range(0, x.shape[0], rows):
        out[i:i+rows] = torch.nanquantile(windows[i:i+rows], q, dim=-1)
    return out


def detect_bad_voxels(cube, variance, valid_mask=None, device=None, return_info=False, **params):
    """
    Field-wide mask of the bad voxels of a MUSE NFM cube. It needs neither a source list nor a DQ extension (the pipeline cubes have none).

    Stage 1, STAT: the STAT sigma of a voxel exceeds `stat_ratio` x its normal value, the larger of the median sigma of the channel and
    of the median sigma of the 5x5 spatial neighbours (the latter keeps the shot noise of bright sources from being flagged). These voxels
    are treated as missing in stage 2.

    Stage 2a, DATA, faint pixels: a delta in the spectrum which the neighbours do not have. The spectral delta is a robust second difference,
    d = v[k] - median(v[k-5 .. k-2], v[k+2 .. k+5]) (the adjacent channels are left out: artifacts are up to 3 channels wide);
    e = d - median of d over the 8 neighbours removes what the neighbours share (sky-line residuals, the lines of a source); z = e / noise
    (see below). A 'dip' has z < -z_threshold, a 'spike' z > z_threshold and at most 4 deviating channels within +-8 (spectrally
    isolated); in both cases at most 2 of the 8 neighbours may share the delta, so that a narrow line of a point source survives.

    Stage 2b, DATA, bright pixels: flicker. Where the upper envelope of the pixel's flux (running `flicker_quantile` over +-`flicker_window`
    channels) exceeds `flicker_min_flux`, the pixel is compared with its adjacent pixels instead: q = v / median of the 8 neighbours. A genuine
    spectral feature scales all of them together and leaves q unchanged. The reference is the upper envelope of q (the depressed state is
    the bad one, even where it is the majority): 'flicker' has q < (1 - flicker_drop) x envelope with a flux deficit above flicker_z x noise,
    a 'spike' is the mirror case (z_threshold, spectrally isolated). Stage 2a does not apply to these voxels.

    Noise. The STAT sigma is right for the photon noise of sources but about 2x too low in the sky (measured: scatter / STAT = 1.0-1.2 on
    source pixels of 60-800 flux units, 1.9-2.5 in the sky). Stage 2a scales the empirical noise of the channel (robust scatter over the
    field) with the STAT sigma of the 5x5 neighbours of the candidate relative to the channel median: right where the background is
    noisier, cautious on sources; the candidate's own STAT sigma is not used, as it contains the photon noise of the spike itself.
    Stage 2b, where the photon noise dominates, adds the excess of the STAT variance over the sky one to the empirical sky variance, plus
    2 % of the flux.

    Args:
        cube, variance (Tensor or ndarray): [N_wvl, H, W] DATA and STAT (variance) cubes; missing voxels have variance <= 0 or NaN.
        valid_mask (optional): [H, W] (or [1, H, W]), non-zero inside the field.
        device: where the blocks are processed (default: the device of the cube).
        return_info (bool): also return a dict of diagnostics, see below.
        **params: overrides of BAD_VOXEL_DEFAULTS.

    Returns:
        DataFrame, one row per bad voxel: wavelength_index, y, x, value, kind ('stat' | 'dip' | 'spike' | 'flicker'), score (the sigma ratio
        for 'stat', z for 'dip' and 'spike', q / envelope for 'flicker').
        If return_info: also {'bright_row': [H, W] long, row of the spaxel in 'bright_mask' or -1; 'bright_mask': [N_bright, N_wvl] bool, the
        voxels handled by stage 2b; 'noise_ratio': [N_wvl] empirical / STAT noise of the sky; 'skipped': [N_wvl] bool, channels left out of
        stage 2}.
    """
    unknown = set(params) - set(BAD_VOXEL_DEFAULTS)
    if unknown:
        raise TypeError(f"Unknown parameters of detect_bad_voxels: {sorted(unknown)}")
    p = {**BAD_VOXEL_DEFAULTS, **params}

    SHARED_Z, MAX_SHARED = 3.0, 2       # a neighbour (or another channel) deviates beyond SHARED_Z sigma; neighbours allowed to share a delta
    HALF_SUPPORT, MAX_SUPPORT = 8, 4    # spectral isolation of a spike: deviating channels within +-HALF_SUPPORT
    EDGE = 3                            # channels left out next to dead channels and to the ends of the cube
    BASELINE = (-5, -4, -3, -2, 2, 3, 4, 5) # channels, relative to a voxel, which give the baseline of its spectral delta
    VARIANCE_D = 1 + 0.5 * np.pi / 8    # variance of d relative to that of a voxel: the median of the 8 baseline samples adds to it
    RELATIVE_NOISE = 0.02               # noise floor of bright pixels, as a fraction of their flux
    nan, halo = float('nan'), HALF_SUPPORT + max(BASELINE)

    cube, variance = torch.as_tensor(cube), torch.as_tensor(variance)
    N, H, W = cube.shape
    device = cube.device if device is None else torch.device(device)
    valid_cpu = torch.ones(H, W, dtype=torch.bool) if valid_mask is None else (torch.as_tensor(valid_mask).reshape(H, W) > 0).cpu()
    valid, n_valid = valid_cpu.to(device), valid_cpu.sum().clamp_min(1).item()

    def load(channels, ys=None, xs=None):
        """ DATA and STAT sigma of a block (or of selected spaxels), missing voxels as NaN. """
        v, s = cube[channels], variance[channels]
        if ys is not None:
            v, s = v[:, ys, xs], s[:, ys, xs]
        v, s = v.to(device=device, dtype=torch.float32), s.to(device=device, dtype=torch.float32)
        missing = ~(s > 0) | ~torch.isfinite(v)
        return v.masked_fill(missing, nan), s.clamp_min(0).sqrt().masked_fill(missing, nan)

    sky_sigma   = torch.full((N,), nan, device=device)             # empirical noise of a sky voxel, per channel
    sky_stat    = torch.full((N,), nan, device=device)             # STAT sigma of a sky voxel, per channel
    skipped     = torch.ones(N, dtype=torch.bool, device=device)   # channels left out of stage 2
    n_bright    = torch.zeros(H, W, dtype=torch.long, device=device)
    found       = {'stat': [], 'dip': [], 'spike': [], 'flicker': [], 'bright spike': []}

    # ---------------------------------------------------------- Stages 1 and 2a: blocks of channels with a spectral halo
    for k0 in range(0, N, int(p['block_size'])):
        a, b = max(0, k0 - halo), min(N, k0 + int(p['block_size']) + halo)
        i0, i1 = k0 - a, min(k0 + int(p['block_size']), N) - a      # channels of the block itself, the rest is the halo
        v, s = load(slice(a, b))
        v[:, ~valid], s[:, ~valid] = nan, nan
        C, channels = v.shape[0], torch.arange(a, b, device=device)

        dead = torch.isfinite(v).reshape(C, -1).sum(dim=1) < 0.5 * n_valid
        skip = (F.max_pool1d(dead.float()[None, None], 2 * EDGE + 1, 1, EDGE)[0, 0] > 0) | (channels < EDGE) | (channels >= N - EDGE)

        # Stage 1: the local reference is only needed where the sigma exceeds the threshold relative to the channel
        s_channel = s.reshape(C, -1).nanmedian(dim=1).values
        c, y, x = torch.nonzero(s > p['stat_ratio'] * s_channel[:, None, None], as_tuple=True)
        if len(c):
            s_local = _nanmedian_exact(_neighbours_at(s, c, y, x, radius=2))
            ratio = s[c, y, x] / torch.maximum(s_channel[c], torch.nan_to_num(s_local, nan=0.0))
            hit = ratio > p['stat_ratio']
            c, y, x, ratio = c[hit], y[hit], x[hit], ratio[hit]
            core = (c >= i0) & (c < i1)
            found['stat'].append((c[core] + a, y[core], x[core], v[c, y, x][core], ratio[core]))
            v[c, y, x], s[c, y, x] = nan, nan

        n_bright += (v[i0:i1] >= p['flicker_min_flux']).sum(dim=0)

        # Stage 2a: spectral delta, then what is left of it after the neighbours' delta is removed
        reach  = max(BASELINE)
        padded = F.pad(v, (0, 0, 0, 0, reach, reach), value=nan)
        d = v - _nanmedian_exact(torch.stack([padded[reach+o : reach+o+C] for o in BASELINE], dim=-1), min_count=5)
        del padded
        e = d - _nanmedian_exact(_neighbours(d), min_count=5)
        sigma_e, sigma_d = _robust_sigma(e), _robust_sigma(d)
        skip |= ~(sigma_e > 0) | ~(sigma_d > 0) | ~(s_channel > 0)

        sky_sigma[a+i0:a+i1], sky_stat[a+i0:a+i1], skipped[a+i0:a+i1] = (sigma_d / VARIANCE_D**0.5)[i0:i1], s_channel[i0:i1], skip[i0:i1]

        # Significance of the delta of every voxel with its own STAT sigma: used for the neighbours and the other channels of a candidate
        z_d = d / torch.maximum(sigma_d[:, None, None], (sigma_d / s_channel)[:, None, None] * torch.nan_to_num(s, nan=0.0))

        candidates = e.abs() > p['z_threshold'] * sigma_e[:, None, None]
        candidates[:i0], candidates[i1:] = False, False
        candidates[skip] = False
        c, y, x = torch.nonzero(candidates, as_tuple=True)
        if len(c):
            # Noise of the candidate from the STAT sigma of its neighbours: its own one contains the photon noise of the spike itself
            s_local = _nanmedian_exact(_neighbours_at(s, c, y, x, radius=2))
            z = e[c, y, x] / torch.maximum(sigma_e[c], sigma_e[c] / s_channel[c] * torch.nan_to_num(s_local, nan=0.0))
            sign = torch.sign(z)

            # Spatial isolation: at most MAX_SHARED neighbours have the same delta, and the remaining ones do not have it on average
            shared = torch.nan_to_num(_neighbours_at(z_d, c, y, x) * sign[:, None], nan=0.0).sort(dim=1, descending=True).values
            rest = shared[:, MAX_SHARED:]
            isolated = ((shared > SHARED_Z).sum(dim=1) <= MAX_SHARED) & (rest.mean(dim=1) * rest.shape[1]**0.5 <= SHARED_Z)

            # Spectral isolation: deviating channels of the same spaxel within +-HALF_SUPPORT
            offsets = c[:, None] + torch.arange(-HALF_SUPPORT, HALF_SUPPORT + 1, device=device)[None]
            deviating = torch.nan_to_num(z_d[offsets.clamp(0, C - 1), y[:, None], x[:, None]], nan=0.0).abs() > SHARED_Z
            support = (deviating & (offsets >= 0) & (offsets < C)).sum(dim=1)

            for kind, sel in (('dip', (z < -p['z_threshold']) & isolated), ('spike', (z > p['z_threshold']) & isolated & (support <= MAX_SUPPORT))):
                found[kind].append((c[sel] + a, y[sel], x[sel], v[c, y, x][sel], z[sel]))

        del v, s, d, e, z_d, candidates

    def collect(kind):
        """ (k, y, x, value, score) of the voxels of a kind, on CPU. """
        if not found[kind]:
            return tuple(torch.empty(0, dtype=t) for t in (torch.long, torch.long, torch.long, torch.float32, torch.float32))
        return tuple(torch.cat([part[i] for part in found[kind]]).cpu() for i in range(5))

    # ---------------------------------------------------------- Stage 2b: the spaxels which reach the flicker level
    stat = collect('stat')
    stat_channels = {}                                           # spaxel -> its stage-1 channels, which are missing data here too
    for k, sid in zip(stat[0].tolist(), (stat[1] * W + stat[2]).tolist()):
        stat_channels.setdefault(sid, []).append(k)

    # A spaxel can only reach the level if several of its channels do
    bright_y, bright_x = torch.nonzero((n_bright >= 3).cpu(), as_tuple=True)
    bright_row  = torch.full((H, W), -1, dtype=torch.long)
    bright_mask = []
    dy, dx = (o.cpu() for o in _spatial_offsets(1, 'cpu'))
    every = slice(None)

    for j in range(0, len(bright_y), 128):
        ys, xs = bright_y[j:j+128], bright_x[j:j+128]
        n = len(ys)
        # The spaxels and their 8 neighbours: [n, 9, N], the spaxel itself first
        Y, X = torch.cat([ys[:, None], ys[:, None] + dy[None]], dim=1), torch.cat([xs[:, None], xs[:, None] + dx[None]], dim=1)
        inside = (Y >= 0) & (Y < H) & (X >= 0) & (X < W)
        Y, X = Y.clamp(0, H - 1), X.clamp(0, W - 1)
        v, s = load(every, Y.reshape(-1), X.reshape(-1))
        v, s = v.T.reshape(n, 9, N), s.T.reshape(n, 9, N)
        outside = ~(inside & valid_cpu[Y, X]).to(device)
        v[outside], s[outside] = nan, nan
        for row, col in torch.nonzero(inside, as_tuple=False).tolist():
            flagged = stat_channels.get(int(Y[row, col]) * W + int(X[row, col]))
            if flagged:
                v[row, col, flagged], s[row, col, flagged] = nan, nan

        ring   = _nanmedian_exact(v[:, 1:].permute(0, 2, 1), min_count=5)            # [n, N]
        s_ring = _nanmedian_exact(s[:, 1:].permute(0, 2, 1), min_count=5)
        v, s = v[:, 0], s[:, 0]

        level  = _running_quantile(v, int(p['flicker_window']), p['flicker_quantile'])
        bright = (level >= p['flicker_min_flux']) & ~skipped[None]
        # The ratio is only meaningful where the neighbours carry a clear signal themselves
        q = torch.where(ring > 0.05 * p['flicker_min_flux'], v / ring, torch.full_like(v, nan))
        envelope = _running_quantile(q, int(p['flicker_window']), p['flicker_quantile'])
        expected = envelope * ring

        def voxel_noise(s_voxel, flux):
            return torch.sqrt(sky_sigma[None]**2 + (torch.nan_to_num(s_voxel, nan=0.0)**2 - sky_stat[None]**2).clamp_min(0) + (RELATIVE_NOISE * flux)**2)

        # Noise of the difference between the pixel and what its neighbours predict: the voxel (at the larger of its own STAT sigma and
        # that of the neighbours, as a depressed voxel has a lower one) and the median of the neighbours, scaled by the envelope. On the
        # slope of a PSF the neighbours differ so much that their median is set by the two middle ones: half the variance of one of them
        noise = torch.sqrt(voxel_noise(torch.maximum(torch.nan_to_num(s, nan=0.0), torch.nan_to_num(s_ring, nan=0.0)), expected)**2
                           + 0.5 * (envelope * voxel_noise(s_ring, ring))**2)

        flicker = bright & (q < (1 - p['flicker_drop']) * envelope) & (expected - v > p['flicker_z'] * noise)
        above   = bright & (q > (1 + p['flicker_drop']) * envelope) & (v - expected > p['z_threshold'] * noise)
        support = F.avg_pool1d(above.float()[:, None], 2 * HALF_SUPPORT + 1, 1, HALF_SUPPORT, count_include_pad=True)[:, 0] * (2 * HALF_SUPPORT + 1)
        spike   = above & (support <= MAX_SUPPORT + 0.5)

        for kind, sel, score in (('flicker', flicker, q / envelope), ('bright spike', spike, (v - expected) / noise)):
            row, k = torch.nonzero(sel, as_tuple=True)
            found[kind].append((k, ys.to(device)[row], xs.to(device)[row], v[row, k], score[row, k]))

        has_bright = bright.any(dim=1).cpu()
        bright_row[ys[has_bright], xs[has_bright]] = sum(len(m) for m in bright_mask) + torch.arange(int(has_bright.sum()))
        bright_mask.append(bright.cpu()[has_bright])

    bright_mask = torch.cat(bright_mask) if bright_mask else torch.zeros(0, N, dtype=torch.bool)

    # ---------------------------------------------------------- Table. Stage 2a does not apply to the voxels of stage 2b
    rows = []
    for kind in ('stat', 'dip', 'spike', 'flicker', 'bright spike'):
        k, y, x, value, score = collect(kind)
        if kind in ('dip', 'spike') and len(k) and len(bright_mask):
            row = bright_row[y, x]
            keep = ~((row >= 0) & bright_mask[row.clamp_min(0), k])
            k, y, x, value, score = (t[keep] for t in (k, y, x, value, score))
        rows.append(pd.DataFrame({
            'wavelength_index': k.numpy(), 'y': y.numpy(), 'x': x.numpy(), 'value': value.numpy(), 'kind': kind.split()[-1], 'score': score.numpy()
        }))

    table = pd.concat(rows, ignore_index=True).drop_duplicates(['wavelength_index', 'y', 'x'])
    table = table.sort_values(['wavelength_index', 'y', 'x'], ignore_index=True)

    if return_info:
        return table, {'bright_row': bright_row, 'bright_mask': bright_mask, 'noise_ratio': (sky_sigma / sky_stat).cpu(), 'skipped': skipped.cpu()}
    return table


def spectral_bin_edges(λ_bins, λ_full):
    """
    Channel ranges [start, end) of the full-resolution cube summed into the slices of the binned cube (the cache read by LoadCachedDataMUSE):
    the bin edges snapped to the closest channel, as GetSpectralCubeAndHeaderData does, without the bin of the Na-notch filter.

    Args:
        λ_bins: wavelengths of the bin edges ('wvl bins' of the cache).
        λ_full: wavelengths of the channels of the full cube (uniform grid), same units.

    Returns:
        int ndarray [N_bins, 2].
    """
    λ_bins, λ_full = np.asarray(λ_bins, dtype=float).ravel(), np.asarray(λ_full, dtype=float)
    ids = np.clip(np.rint((λ_bins - λ_full[0]) / (λ_full[1] - λ_full[0])), 0, len(λ_full) - 1).astype(int)
    in_cube = ~((λ_bins[:-1] < 589) & (λ_bins[1:] > 589))   # the bin of the Na notch (589 nm) is not in the binned cube
    return np.stack([ids[:-1], ids[1:]], axis=1)[in_cube]


def repair_binned_slices(binned, cube, variance, table, edges, tolerance=1e-4, reach=24):
    """
    Remove bad voxels from spectrally binned slices, in place.

    A slice is a multiple of the sum of the cube over its bin, missing voxels counting as zeros. In every (slice, pixel) which contains bad
    voxels, each of them is replaced by a local estimate, the Gaussian-weighted mean of the good voxels of the same pixel in the nearby
    channels (the mean of the good voxels of the bin where there are none nearby), and the sum is taken again. A local estimate is needed
    because the bad channels of a flickering pixel are not spread evenly over a bin while the spectrum has a slope. All other pixels are
    left as they are.

    Args:
        binned (Tensor): [N_slices, H, W], modified in place.
        cube, variance (Tensor): [N_wvl, H, W] full cube and its variance (missing voxels: variance <= 0).
        table (DataFrame): the bad voxels, columns wavelength_index, y, x (see detect_bad_voxels).
        edges: [N_slices, 2] channel ranges [start, end) of the slices (see spectral_bin_edges).
        tolerance (float): a slice which deviates from scale x bin sum by more than this fraction of its maximum is not repaired.
        reach (int): half-width [channels] of the window of the local estimate; the Gaussian weights have sigma = reach / 3.

    Returns:
        dict: 'repaired' (pixels changed), 'no_good_voxels' (pixels left as they are because no good voxel remains in the bin),
        'skipped_slices' (indices of the slices which are not a multiple of the bin sum).
    """
    summary = {'repaired': 0, 'no_good_voxels': 0, 'skipped_slices': []}
    if table is None or len(table) == 0:
        return summary

    N, W = cube.shape[0], cube.shape[-1]
    k, pixel = table['wavelength_index'].to_numpy(), table['y'].to_numpy() * W + table['x'].to_numpy()
    kernel = torch.exp(-0.5 * (torch.arange(-reach, reach + 1, dtype=torch.float64) / (reach / 3))**2)[None, None]

    for i, (a, b) in enumerate(np.asarray(edges, dtype=int)):
        in_bin = (k >= a) & (k < b)
        if not in_bin.any():
            continue

        bin_sum = torch.nan_to_num(cube[a:b]).sum(dim=0, dtype=torch.float64).to(binned.device)
        reference = binned[i].to(torch.float64)
        scale = (reference * bin_sum).sum() / bin_sum.square().sum()
        if not bool((reference - scale * bin_sum).abs().max() <= tolerance * reference.abs().max()):
            summary['skipped_slices'].append(i)
            continue

        # Spectra of the affected pixels over the bin and `reach` channels on both sides: [N_pixels, N_channels]
        pixels = np.unique(pixel[in_bin])
        ys, xs = torch.as_tensor(pixels // W), torch.as_tensor(pixels % W)
        lo, hi = max(a - reach, 0), min(b + reach, N)
        spectra = torch.nan_to_num(cube[lo:hi, ys, xs]).to(torch.float64).T
        good    = (variance[lo:hi, ys, xs] > 0).T.clone()
        nearby  = (k >= lo) & (k < hi) & np.isin(pixel, pixels)
        bad     = torch.zeros_like(good)
        bad[torch.as_tensor(np.searchsorted(pixels, pixel[nearby])), torch.as_tensor(k[nearby] - lo)] = True
        good   &= ~bad

        # Local estimate at every channel: normalized convolution of the good voxels along the spectrum
        weight   = F.conv1d(good.to(torch.float64)[:, None], kernel, padding=reach)[:, 0]
        estimate = F.conv1d((spectra * good)[:, None], kernel, padding=reach)[:, 0] / weight.clamp_min(1e-12)

        in_slice = slice(a - lo, b - lo)
        spectra, good, bad, weight, estimate = (t[:, in_slice] for t in (spectra, good, bad, weight, estimate))
        n_good   = good.sum(dim=1)
        bin_mean = (spectra * good).sum(dim=1) / n_good.clamp_min(1)
        estimate = torch.where(weight > 1e-6, estimate, bin_mean[:, None].expand_as(estimate))

        repaired = scale.cpu() * ((spectra * good).sum(dim=1) + (estimate * bad).sum(dim=1))
        has_good = n_good > 0
        binned[i, ys[has_good], xs[has_good]] = repaired[has_good].to(device=binned.device, dtype=binned.dtype)

        summary['repaired'] += int(has_good.sum())
        summary['no_good_voxels'] += int((~has_good).sum())

    if summary['skipped_slices']:
        import warnings
        warnings.warn(f"Binned slices {summary['skipped_slices']} are not a multiple of the sum of the cube over their bin: bad voxels not removed there.")

    return summary



def range_overlap(v_min, v_max, h_min, h_max):
    start_of_overlap, end_of_overlap = max(v_min, h_min), min(v_max, h_max)
    return 0.0 if start_of_overlap > end_of_overlap else (end_of_overlap-start_of_overlap) / (v_max-v_min)


def compute_wavelength_bins(λs, bad_ranges, n_bins=None, target_width=None, min_ratio=0.1):
    """
    Build ~equal-width spectral bins over λs while excluding bad wavelength ranges.

    Parameters
    ----------
    λs : 1D array (monotonic increasing), sampling grid
    bad_ranges : array-like of shape (m, 2), [[λ_lo, λ_hi], ...], inclusive in wavelength units
    n_bins : int, optional
        Desired total number of bins over all *good* wavelengths.
    target_width : float, optional
        Target bin width in wavelength units (use this instead of n_bins).
    min_ratio : float,
        After snapping edges to λs, any bin narrower than (min_ratio * median_width)
        will be repaired (merged with a neighbor).
    xp : numpy-like module (e.g. numpy or cupy). If None, inferred from λs.__array_namespace__.

    Returns
    -------
    λ_bins : 1D array of bin edges in wavelength units (length = nbins+1)
    bin_ids : 1D array of indices into λs for those edges
    """

    if_cupy = lambda x: x.get() if ('cupy' in str(type(x)).lower()) else x

    bad_ranges = if_cupy(bad_ranges)
    λs = if_cupy(λs)
               
    # --- sort & normalize bad ranges and clip to [λmin, λmax] ---
    λmin, λmax = float(λs[0]), float(λs[-1])
    if bad_ranges.size:
        bad = bad_ranges.copy()
        bad = bad[np.argsort(bad[:, 0])]
        # merge overlapping/adjacent bad intervals
        merged = []
        cur_lo, cur_hi = float(bad[0,0]), float(bad[0,1])
        for lo, hi in bad[1:]:
            lo, hi = float(lo), float(hi)
            if lo <= cur_hi:  # overlap/adjacent
                cur_hi = max(cur_hi, hi)
            else:
                merged.append([cur_lo, cur_hi])
                cur_lo, cur_hi = lo, hi
        merged.append([cur_lo, cur_hi])
        bad = np.asarray(merged, dtype=float)
        # clip to global bounds
        bad[:,0] = np.clip(bad[:,0], λmin, λmax)
        bad[:,1] = np.clip(bad[:,1], λmin, λmax)
    else:
        bad = np.empty((0,2), dtype=float)

    # --- compute good intervals by subtracting bad from [λmin, λmax] ---
    good = []
    cur = λmin
    for lo, hi in bad:
        lo, hi = float(lo), float(hi)
        if cur < lo:
            good.append([cur, lo])
        cur = max(cur, hi)
    if cur < λmax:
        good.append([cur, λmax])
    good = np.asarray(good, dtype=float)

    # If everything is bad, return no bins
    if good.size == 0:
        return np.asarray([λmin, λmax]), np.asarray([0, λs.size-1])

    # --- decide target width / number of bins ---
    lengths = good[:,1] - good[:,0]
    total_len = float(lengths.sum())

    if target_width is not None and n_bins is not None:
        # trust n_bins, treat target_width as a hint
        target_width = total_len / int(n_bins)
    elif target_width is not None:
        n_bins = max(int(round(total_len / float(target_width))), 1)
        target_width = total_len / n_bins
    else:
        if n_bins is None:
            # heuristic: aim for ≈ one bin per ~50 samples of λs (tune as you like)
            samples = λs.size
            n_bins = max(int(round(samples / 50.0)), 1)
        target_width = total_len / int(n_bins)

    n_bins = int(max(n_bins, 1))

    # --- allocate bin counts per good interval proportionally to length ---
    # Start with floor allocation and distribute the remainder by largest fractional parts.
    ideal = lengths / target_width
    base = np.floor(ideal).astype(int)
    base = np.maximum(base, 1)  # at least 1 bin per good segment
    deficit = int(n_bins - int(base.sum()))

    if deficit != 0:
        frac = (ideal - base).astype(float)
        order = np.argsort(-frac) if deficit > 0 else np.argsort(frac)  # add to largest frac, remove from smallest
        i = 0
        while deficit != 0 and i < order.size:
            idx = int(order[i])
            new_val = base[idx] + (1 if deficit > 0 else -1)
            # keep at least 1 bin in each segment
            if new_val >= 1:
                base[idx] = new_val
                deficit += (-1 if deficit > 0 else 1)
            i += 1
    per_seg_bins = base  # bins per good segment; sum equals n_bins

    # --- make continuous edges in wavelength space, then snap to λs ---
    edges = []
    for (g0, g1), k in zip(good.tolist(), per_seg_bins.tolist()):
        # k bins -> k+1 edges
        seg_edges = np.linspace(g0, g1, k + 1)
        if edges:
            # drop the first edge to avoid duplication at segment joins
            seg_edges = seg_edges[1:]
        edges.append(seg_edges)
    λ_bins = np.concatenate(edges)

    # snap to nearest available λs and ensure strictly increasing indices
    def closest_idx(vals, grid):
        # vectorized nearest index
        # assumes grid is sorted
        import numpy as _np  # safe to use numpy ops on host for indexing math
        grid_np = _np.asarray(grid)
        vals_np = _np.asarray(vals)
        idx = _np.searchsorted(grid_np, vals_np)
        idx = _np.clip(idx, 1, grid_np.size - 1)
        left = grid_np[idx - 1]
        right = grid_np[idx]
        choose_right = (vals_np - left) > (right - vals_np)
        idx = idx + choose_right.astype(_np.int64) - 1
        return idx

    bin_ids = closest_idx(λ_bins, λs)
    # enforce strictly increasing and unique edges
    bin_ids = np.asarray(bin_ids, dtype=int)
    bin_ids = np.maximum.accumulate(bin_ids)
    # remove duplicates (zero-width after snapping)
    keep = np.concatenate([np.asarray([True]), np.diff(bin_ids) > 0])
    bin_ids = bin_ids[keep]
    λ_bins = λs[bin_ids]

    # --- repair: avoid any significantly thin bins after snapping ---
    widths = np.diff(λ_bins)
    if widths.size:
        med_w = float(np.median(widths))
        min_w = med_w * float(min_ratio)

        # merge any bin that falls below min_w with its thinner neighbor side
        # iterate until stable or single pass (single pass is usually enough)
        changed = True
        while changed and widths.size:
            changed = False
            too_thin = np.where(widths < min_w)[0]
            if too_thin.size:
                changed = True
                i = int(too_thin[0])
                # merge bin i with the neighbor that yields less distortion
                if i == 0:
                    # merge with right neighbor
                    λ_bins = np.delete(λ_bins, i + 1)
                elif i == widths.size - 1:
                    # merge with left neighbor
                    λ_bins = np.delete(λ_bins, i)
                else:
                    left_w = float(widths[i - 1])
                    right_w = float(widths[i + 1])
                    # prefer merging across the smaller adjacent width to smooth variation
                    if right_w < left_w:
                        λ_bins = np.delete(λ_bins, i + 1)  # remove right edge, merge with right
                    else:
                        λ_bins = np.delete(λ_bins, i)      # remove left edge, merge with left
                # recompute
                bin_ids = closest_idx(λ_bins, λs)
                bin_ids = np.asarray(bin_ids, dtype=int)
                bin_ids = np.maximum.accumulate(bin_ids)
                keep = np.concatenate([np.asarray([True]), np.diff(bin_ids) > 0])
                bin_ids = bin_ids[keep]
                λ_bins = λs[bin_ids]
                widths = np.diff(λ_bins)

    # Ensure that the upper limit of Na-filter is covered
    id_insert_binned = find_closest_λ(bad_ranges[-1][-1], λ_bins)
    id_insert_full   = find_closest_λ(bad_ranges[-1][-1], λs)

    λ_bins  = np.insert(λ_bins,  id_insert_binned, bad_ranges[-1][-1])
    bin_ids = np.insert(bin_ids, id_insert_binned, id_insert_full)

    return λ_bins, bin_ids


def GetSpectralCubeAndHeaderData(
    hdul_cube: fits.HDUList,
    show_plots: bool = False,
    crop_cube: bool | tuple[slice, slice] = False,
    extract_spectrum: bool = False,
    impaint: bool = False,
    wvl_bins: np.ndarray | None = None,
    verbose: bool = False
) -> tuple[dict, pd.DataFrame, dict]:

    # Extract spectral range information
    start_spaxel = hdul_cube[1].header['CRPIX3']
    num_λs = int(hdul_cube[1].header['NAXIS3']-start_spaxel+1)
    Δλ     = hdul_cube[1].header['CD3_3' ] / 10.0 # [nm]
    λ_min  = hdul_cube[1].header['CRVAL3'] / 10.0 # [nm]
    λs     = np.arange(num_λs) * Δλ + λ_min
    λ_max  = λs.max()

    # 1 [erg] = 10^−7 [J]
    # 1 [Angstrom] = 10 [nm]
    # 1 [cm^2] = 0.0001 [m^2]
    # [10^-20 * erg / s / cm^2 / Angstrom] = [10^-22 * W/m^2 / nm] = [10^-22 * J/s / m^2 / nm]
    units = hdul_cube[1].header['BUNIT'] # flux units

    # Polychromatic image
    if use_cupy:
        if verbose: print('Transferring the MUSE cube to GPU...')
        cube_data = xp.array(hdul_cube[1].data)
        mempool = xp.get_default_memory_pool()
        pinned_mempool = xp.get_default_pinned_memory_pool()
    else:
        cube_data = hdul_cube[1].data

    white = xp.nan_to_num(cube_data).sum(axis=0)

    if extract_spectrum:
        if verbose: print('Extracting the target\'s spectrum...')
        _, _, max_id = GetROIaroundMax(white, 10) # TODO: this function is redundant
        spectrum = GetSpectrum(cube_data, max_id, radius=5)
    else:
        spectrum = xp.ones_like(λs)

    # Pre-defined bad wavelengths ranges
    bad_wvls = np.array([[450, 478], [577, 606]])
    bad_ids  = np.array([find_closest_λ(wvl, λs) for wvl in bad_wvls.flatten()], dtype='int').reshape(bad_wvls.shape)
    valid_λs = np.ones_like(λs)

    for i in range(len(bad_ids)):
        valid_λs[bad_ids[i,0]:bad_ids[i,1]+1] = 0
        bad_wvls[i,:] = np.array([λs[bad_ids[i,0]], λs[bad_ids[i,1]+1]])

    if wvl_bins is not None:
        if verbose: print('Using pre-defined wavelength bins...')
        λ_bins_smart = wvl_bins
        bins_smart = np.array([find_closest_λ(wvl, λs) for wvl in λ_bins_smart.flatten()], dtype='int')
        
    else:
        if verbose: print('Computing wavelength bins...')
        λ_bins_smart, bins_smart = compute_wavelength_bins(λs, bad_wvls, n_bins=31, min_ratio=0.1)

    if verbose:
        print('Wavelength bins, [nm]:')
        print(*λ_bins_smart.astype('int'))

    if isinstance(crop_cube, tuple):
        ROI = crop_cube
    elif crop_cube:
        _, ROI, _ = GetROIaroundMax(white, win=200)
    else:
        ROI = (slice(0, white.shape[0]), slice(0, white.shape[1]))

    progress_bar = tqdm if verbose else lambda x: x

    # Generate binned cubes
    if verbose: print('Generating binned data cubes...')
    data_binned = xp.zeros([len(λ_bins_smart)-1, white[ROI].shape[0], white[ROI].shape[1]])
    # Spectral scatter within each bin. This is not the variance stored in the
    # MUSE FITS STAT extension; LoadCachedDataMUSE reads that separately.
    std_binned  = xp.zeros([len(λ_bins_smart)-1, white[ROI].shape[0], white[ROI].shape[1]])
    # Central λs at each spectral bin
    wavelengths = xp.zeros(len(λ_bins_smart)-1)
    flux        = xp.zeros(len(λ_bins_smart)-1)

    bad_layers     = [] # list of corrupted spectral slices (excluding the Na-filter)
    bins_to_ignore = [] # list of corrupted spectral slices (including Na-filter)

    # Loop over spectral bins
    if verbose:
        print(f'Processing spectral bins on {"GPU" if use_cupy else "CPU"}...')

    for bin in progress_bar( range(len(bins_smart)-1) ):
        chunk       = cube_data[ bins_smart[bin]:bins_smart[bin+1], ROI[0], ROI[1] ]
        wvl_chunck  = λs[bins_smart[bin]:bins_smart[bin+1]]
        flux_chunck = spectrum[bins_smart[bin]:bins_smart[bin+1]]

        # Check if it is a sodium filter range
        if range_overlap(wvl_chunck.min(), wvl_chunck.max(), bad_wvls[1][0], bad_wvls[1][1]) > 0.9:
            bins_to_ignore.append(bin)
            continue

        for i in range(chunk.shape[0]):
            layer = chunk[i,:,:]
            if xp.isnan(layer).sum() > layer.size//2: # if more than 50% of the pixela on image are NaN
                bad_layers.append((bin, i))
                wvl_chunck[i]  = xp.nan
                flux_chunck[i] = xp.nan
                continue
            else:
                if impaint:
                    # Inpaint bad pixels per spectral slice
                    # l_std = layer.flatten().std()
                    mask_inpaint = xp.zeros_like(layer, dtype=xp.int8)
                    mask_inpaint[xp.where(xp.isnan(layer))] = 1
                    # mask_inpaint[xp.where(layer < -l_std)] = 1
                    mask_inpaint[xp.where(layer < -1e3)] = 1
                    # mask_inpaint[xp.where(xp.abs(layer) < 1e-9)] = 1
                    # mask_inpaint[xp.where(layer >  5*l_std)] = 1
                    if use_cupy:
                        chunk[i,:,:] = xp.array(
                            inpaint.inpaint_biharmonic(
                                image = xp.asnumpy(layer),
                                mask  = xp.asnumpy(mask_inpaint)
                            ),
                            dtype=xp.float32
                        )
                    else:
                        chunk[i,:,:] = inpaint.inpaint_biharmonic(layer, mask_inpaint)
                else:
                    chunk[i,:,:] = xp.nan_to_num(layer, nan=0.0)

        data_binned[bin,:,:] = xp.nansum(chunk, axis=0)
        std_binned [bin,:,:] = xp.nanstd(chunk, axis=0)
        wavelengths[bin]     = xp.nanmean(xp.array(wvl_chunck)) # central wavelength for this bin
        flux[bin]            = xp.nanmean(xp.array(flux_chunck))

    # Send back to RAM
    if use_cupy:
        spectrum    = xp.asnumpy(spectrum)
        data_binned = xp.asnumpy(data_binned)
        std_binned  = xp.asnumpy(std_binned)
        wavelengths = xp.asnumpy(wavelengths)
        flux        = xp.asnumpy(flux)
        white       = xp.asnumpy(white)

    # Generate spectral plot (if applies)
    fig_handler = None
    if show_plots and extract_spectrum:
        if verbose: print("Generating spectral plot...")
        # Initialize arrays using np.zeros_like to match λs shape
        Rs, Gs, Bs = np.zeros_like(λs), np.zeros_like(λs), np.zeros_like(λs)

        for i, λ in enumerate(λs):
            Rs[i], Gs[i], Bs[i] = wavelength_to_RGB(λ, show_invisible=True)

        # Mask out the bad wavelength ranges
        spectrum_valid = valid_λs * spectrum.copy()

        # Scale the RGB arrays by valid_λs and spectrum
        Rs = Rs * spectrum_valid / np.median(spectrum_valid)
        Gs = Gs * spectrum_valid / np.median(spectrum_valid)
        Bs = Bs * spectrum_valid / np.median(spectrum_valid)

        # Create a color array by stacking and transposing appropriately
        colors = np.dstack([np.vstack([Rs, Gs, Bs])]*2).transpose(2,1,0)

        # Plotting using matplotlib
        fig_handler = plt.figure(dpi=200)
        plt.imshow(colors, extent=[λs.min(), λs.max(), 0, spectrum_valid.max()])
        plt.ylim(0, spectrum_valid.max())
        plt.vlines(λ_bins_smart, 0, spectrum_valid.max(), color='white')  # draw bins borders
        plt.plot(λs, spectrum_valid, linewidth=2.0, color='white')
        plt.plot(λs, spectrum_valid, linewidth=0.5, color='blue')
        plt.xlabel(r"$\lambda$, [nm]")
        plt.ylabel(r"$\left[ 10^{-20} \frac{erg}{s \cdot cm^2 \cdot \AA} \right]$")
        ax = plt.gca()
        ax.set_aspect(np.ptp(λs)/np.max(spectrum_valid)/2.5) # 1:2.5 aspect ratio


    data_binned = np.delete(data_binned, bins_to_ignore, axis=0)
    std_binned  = np.delete(std_binned,  bins_to_ignore, axis=0)
    wavelengths = np.delete(wavelengths, bins_to_ignore)
    flux        = np.delete(flux,        bins_to_ignore)

    if verbose:
        print(str(len(bad_layers))+'/'+str(cube_data.shape[0]), '('+str(xp.round(len(bad_layers)/cube_data.shape[0],2))+'%)', 'slices are corrupted')

    del cube_data

    if use_cupy:
        if verbose: print("Deallocating GPU memory...")
        mempool.free_all_blocks()
        pinned_mempool.free_all_blocks()

    # Collect the telemetry from the header
    spectral_info = {
        'spectrum (full)': (λs, spectrum),
        'wvl range':       [λ_min, λ_max, Δλ],  # From header
        'filtered wvls':   bad_wvls,
        'flux units':      units,
        'wvl bins':        λ_bins_smart,  # Wavelength bins
        'wvls binned':     wavelengths,
        'flux binned':     flux,
        'spectrum fig':    fig_handler
    }


    def convert_to_dms(angle):
        is_negative = angle < 0
        angle = abs(angle)
        degrees = int(angle // 10000)
        minutes = int((angle % 10000) // 100)
        seconds = angle % 100
        if is_negative:
            degrees = -degrees
        return degrees, minutes, seconds

    def format_dms(degrees, minutes, seconds):
        return f"{degrees:+03}d{minutes:02}m{seconds:06.3f}s"

    # Try reading NGS coordinate
    try:
        alpha = hdul_cube[0].header[h+'AOS NGS ALPHA'] # Alpha coordinate for the NGS, [hms]
        delta = hdul_cube[0].header[h+'AOS NGS DELTA'] # Delta coordinate for the NGS, [dms]

        # Convert numerical format to [hms] and [dms] string format
        alpha_hms = f"{int(alpha // 10000):02}h{int((alpha % 10000) // 100):02}m{alpha % 100:06.3f}s"
        delta_dms = format_dms(*convert_to_dms(delta))

        coord_NGS = SkyCoord(alpha_hms, delta_dms, frame='icrs')

        ra_NGS, dec_NGS = (coord_NGS.ra.deg, coord_NGS.dec.deg)
        
    except:
        ra_NGS, dec_NGS = (None, None)


    '''
    ra_sci  = hdul_cube[0].header['RA']
    dec_sci = hdul_cube[0].header['DEC']

    coord_science = SkyCoord(ra=ra_sci*u.deg, dec=dec_sci*u.deg, frame='icrs')

    tel_alt = hdul_cube[0].header[h+'TEL ALT']
    tel_az  = hdul_cube[0].header[h+'TEL AZ']

    altaz = AltAz(alt=tel_alt*u.deg, az=tel_az*u.deg, location=UT4_location, obstime=Time(start_time))

    coord_VLT = SkyCoord(altaz, frame='altaz', obstime=start_time)

    # Extract RA and Dec in degrees
    ra_VLT  = coord_VLT.icrs.ra.deg
    dec_VLT = coord_VLT.icrs.dec.deg

    print( coord_VLT.separation(coord_science).degree )
    print( coord_VLT.separation(coord_NGS).degree )
    print( coord_science.separation(coord_NGS).degree )
    '''

    parang = (hdul_cube[0].header[h+'TEL PARANG END' ] + hdul_cube[0].header[h+'TEL PARANG START']) * 0.5
    alt    = hdul_cube[0].header[h+'TEL ALT']

    try:
        if h+'INS DROT START' in hdul_cube[0].header:
            derot_ang = (hdul_cube[0].header[h+'INS DROT START'] + hdul_cube[0].header[h+'INS DROT END']) * 0.5
        else:
            derot_ang = hdul_cube[0].header[h+'INS DROT END']
    except:
        derot_ang = -0.5 * (parang + alt)

    derot_ang += 360 if derot_ang < -180 else 0
    derot_ang -= 360 if derot_ang >  180 else 0

    if h+'SEQ NGS MAG' in hdul_cube[0].header:
        NGS_mag = hdul_cube[0].header[h+'SEQ NGS MAG']
    else:
        NGS_mag = None

    observation = {
        'Date-obs':      hdul_cube[0].header['DATE-OBS'], # UTC
        'Exp. time':     hdul_cube[0].header['EXPTIME'],
        'Tel. altitude': alt,
        'Tel. azimuth':  hdul_cube[0].header[h+'TEL AZ'],
        'Par. angle':    parang,
        'Pupil angle':   pupil_angle_func(parang),
        'Derot. angle':  derot_ang
    }

    science_target = {
        'Science target': hdul_cube[0].header[h+'OBS TARG NAME'],
        'RA (science)':   hdul_cube[0].header['RA'],
        'DEC (science)':  hdul_cube[0].header['DEC'],
    }

    from_header = {
        'Pixel scale (science)': hdul_cube[0].header[h+'OCS IPS PIXSCALE']*1000, #[mas/pixel]
        'Airmass':              (hdul_cube[0].header[h+'TEL AIRM START'] + hdul_cube[0].header[h+'TEL AIRM END']) / 2.0,
        'Seeing (header)':      (hdul_cube[0].header[h+'TEL AMBI FWHM START'] + hdul_cube[0].header[h+'TEL AMBI FWHM END']) / 2.0,
        'Tau0 (header)':         hdul_cube[0].header[h+'TEL AMBI TAU0'],
        'Temperature (header)':  hdul_cube[0].header[h+'TEL AMBI TEMP'],
        'Wind dir (header)':     hdul_cube[0].header[h+'TEL AMBI WINDDIR'],
        'Wind speed (header)':   hdul_cube[0].header[h+'TEL AMBI WINDSP']
    }

    NGS_target = {
        'NGS RA':  ra_NGS,
        'NGS DEC': dec_NGS,
        'NGS mag': NGS_mag
    }

    try:
        from_header['Strehl (header)'] = hdul_cube[0].header[h+'OBS STREHLRATIO']
    except KeyError:
        try:
            from_header['Strehl (header)'] = hdul_cube[0].header[h+'DRS MUSE RTC STREHL'] #+ hdul_cube[0].header[h+'DRS MUSE RTC STREHERR']*1j
        except KeyError:
            from_header['Strehl (header)'] = np.nan
    else:
        from_header['Strehl (header)'] = np.nan

    multispectral_cubes = {
        'cube':  data_binned,
        'std':   std_binned,
        'white': white[ROI],
    }

    data = science_target | observation | NGS_target | from_header

    data_df = pd.DataFrame(data, index=[0])
    data_df.rename(columns={'Date-obs': 'time'}, inplace=True)
    data_df.set_index('time', inplace=True)
    data_df.index = pd.to_datetime(data_df.index).tz_localize('UTC')
    if verbose: print('Finished processing spectral cube!')

    return multispectral_cubes, data_df, spectral_info


# ------------------------------ Raw header realm ------------------------------------------
def extract_countables_df(hdul, table_name, entry_pattern):
    """ Function to work with header entries which are like SOMETHING_1, SOMETHING_2, ...SOMETHING_N"""
    keys_list = [x for x in hdul[table_name].header.values()]
    max_countables_num = 50
    
    if 'Sec' in keys_list:
        timestamps = pd.to_datetime(time_from_sec_usec(*read_secs_usecs(hdul, table_name)))
    else:
        timestamps = pd.to_datetime(time_from_str(hdul[table_name].data['TIME_STAMP'])).tz_localize('UTC')

    values_dict = {}

    for i in range (0, max_countables_num):
        entry = entry_pattern(i)
        if entry in keys_list:
            values_dict[entry] = hdul[table_name].data[entry]

    return pd.DataFrame(values_dict, index=timestamps)


def convert_to_default_byte_order(df):
    for col in df.columns:
        # 'byteswap' and 'newbyteorder' should be applied to the underlying numpy arrays
        if df[col].dtype.byteorder not in ('<', '=', '|'):
            df[col] = df[col].apply(lambda x: x.byteswap().newbyteorder() if hasattr(x, 'byteswap') else x)
    return df


def GetRawHeaderData(hdul_raw):
    '''Extracts data from the header of raw MUSE fits file'''
    Cn2_data_df, atm_data_df, asm_data_df = None, None, None

    def concatenate_non_empty_dfs(df_list):
        non_empty_dfs = [df for df in df_list if not df.empty]
        if non_empty_dfs:
            return convert_to_default_byte_order(pd.concat(non_empty_dfs, axis=1))

        else:
            return None


    if 'SPARTA_CN2_DATA' in hdul_raw:
        Cn2_data_entries    = ['L0Tot', 'r0Tot', 'seeingTot']
        Cn2_data_countables = ['CN2_ALT', 'CN2_FRAC_ALT', 'ALT', 'L0_ALT']

        Cn2_data_df = [
            extract_countables_df(hdul_raw, 'SPARTA_CN2_DATA', lambda i: f'{x}{i}') for x in Cn2_data_countables
        ] + [
            pd.DataFrame(
                { entry: hdul_raw['SPARTA_CN2_DATA'].data[entry] for entry in Cn2_data_entries if entry in hdul_raw['SPARTA_CN2_DATA'].header.values()},
                index = time_from_sec_usec(*read_secs_usecs(hdul_raw, 'SPARTA_CN2_DATA'))
            )
        ]
        Cn2_data_df = concatenate_non_empty_dfs(Cn2_data_df)


    if 'SPARTA_ATM_DATA' in hdul_raw:
        atm_countables_list = [
            'R0', 'L0', 'SEEING', 'FWHM_GAIN', 'STREHL', 'TURVAR_RES',
            'TURVAR_TOT', 'TUR_ALT', 'TUR_GND', 'SLOPERMSX', 'SLOPERMSY'
        ]

        atm_data_df = [
            extract_countables_df(hdul_raw, 'SPARTA_ATM_DATA', lambda i: f'LGS{i}_{x}') for x in atm_countables_list
        ]
        atm_data_df = concatenate_non_empty_dfs(atm_data_df)


    if 'ASM_DATA' in hdul_raw:
        asm_countables_list =  ['MASS_TURB', 'SLODAR_CNSQ']
        asm_entries = [
            'R0',
            'MASS_FRACGL',
            'DIMM_SEEING',
            'AIRMASS',
            'ASM_RFLRMS',
            'SLODAR_TOTAL_CN2',
            'IA_FWHMLIN',
            'IA_FWHMLINOBS',
            'IA_FWHM',
            'SLODAR_FRACGL_300',
            'SLODAR_FRACGL_500',
            'ASM_WINDDIR_10',
            'ASM_WINDDIR_30',
            'ASM_WINDSPEED_10',
            'ASM_WINDSPEED_30',
        ]

        asm_data_df = [
            extract_countables_df(hdul_raw, 'ASM_DATA', lambda i: f'{x}{i}') for x in asm_countables_list
        ] + [
            pd.DataFrame(
                { entry: hdul_raw['ASM_DATA'].data[entry] for entry in asm_entries if entry in hdul_raw['ASM_DATA'].header.values()},
                index = pd.to_datetime(time_from_str(hdul_raw['ASM_DATA'].data['TIME_STAMP'])).tz_localize('UTC')
            )
        ]
        asm_data_df = concatenate_non_empty_dfs(asm_data_df)

    return Cn2_data_df, atm_data_df, asm_data_df


def FetchFromESOarchive(start_time, end_time, minutes_delta=1, verbose=False):
    start_time_str = (start_time - pd.Timedelta(f'{minutes_delta}m')).tz_localize(None).isoformat()
    end_time_str   = (end_time   + pd.Timedelta(f'{minutes_delta}m')).tz_localize(None).isoformat()

    req_str = lambda system: f'https://archive.eso.org/wdb/wdb/asm/{system}_paranal/query?wdbo=csv&start_date={start_time_str}..{end_time_str}'

    def GetFromURL(request_URL):
        response = requests.get(request_URL)

        if response.status_code == 200:
            csv_data = StringIO(response.text)
            df = pd.read_csv(csv_data)

            if df.columns[0][0] == '#':
                if verbose: print('- No data retrieved')
                return None

            df = df[~df['Date time'].str.contains('#')]
            df.rename(columns={'Date time': 'time'}, inplace=True)
            df['time'] = pd.to_datetime(df['time']).dt.tz_localize('UTC')
            df.set_index('time', inplace=True)
            return df

        else:
            print(f"Failed to retrieve data. HTTP Status code: {response.status_code}")
            return None


    if verbose: print('Querying ASM database...')
    request_asm = req_str('meteo')

    asm_entries = [
        ('tab_press', 0),
        ('tab_presqnh', 0),
        ('tab_temp1', 1), ('tab_temp2', 0), ('tab_temp3', 0), ('tab_temp4', 0),
        ('tab_tempdew1', 0), ('tab_tempdew2', 0), ('tab_tempdew4', 0),
        ('tab_dustl1', 0), ('tab_dustl2', 0), ('tab_dusts1', 0), ('tab_dusts2', 0), ('tab_rain', 0),
        ('tab_rhum1', 0), ('tab_rhum2', 0), ('tab_rhum4', 0),
        ('tab_wind_dir1', 1), ('tab_wind_dir1_180', 0), ('tab_wind_dir2', 0), ('tab_wind_dir2_180', 0),
        ('tab_wind_speed1', 1), ('tab_wind_speed2', 0), ('tab_wind_speedu', 0), ('tab_wind_speedv', 0), ('tab_wind_speedw', 0)
    ]
    request_asm += ''.join([f'&{entry[0]}={entry[1]}' for entry in asm_entries])
    asm_df = GetFromURL(request_asm)


    if verbose: print('Querying MASS-DIMM data...')
    request_massdimm = req_str('mass')

    mass_dimm_entries = [
        ('tab_fwhm', 1),
        ('tab_fwhmerr', 0),
        ('tab_tau', 1),
        ('tab_tauerr', 0),
        ('tab_tet', 0),
        ('tab_teterr', 0),
        ('tab_alt', 0),
        ('tab_alterr', 0),
        ('tab_fracgl', 1),
        ('tab_turbfwhm', 1),
        ('tab_tau0', 1),
        ('tab_tet0', 0),
        ('tab_turb_alt', 0),
        ('tab_turb_speed', 1)
    ]
    request_massdimm += ''.join([f'&{entry[0]}={entry[1]}' for entry in mass_dimm_entries])
    massdimm_df = GetFromURL(request_massdimm)


    if verbose: print('Querying DIMM data...')
    request_dimm = req_str('dimm')
    dimm_entries = [
        ('tab_fwhm', 1),
        ('tab_rfl', 1),
        ('tab_rfl_time', 0)
    ]
    request_dimm += ''.join([f'&{entry[0]}={entry[1]}' for entry in dimm_entries])
    dimm_df = GetFromURL(request_dimm)

    if verbose: print('Querying SLODAR data...')
    request_slodar = req_str('slodar')
    slodar_entries = [
        ('tab_cnsqs_uts', 1),
        ('tab_fracgl300', 1),
        ('tab_fracgl500', 1),
        ('tab_hrsfit', 1),
        ('tab_fwhm', 1)
    ]
    request_slodar += ''.join([f'&{entry[0]}={entry[1]}' for entry in slodar_entries])

    slodar_df = GetFromURL(request_slodar)
    return asm_df, massdimm_df, dimm_df, slodar_df


def create_flat_dataframe(df):
    """" Computes singular values for a specific MUSE NFM sample if there are several values per dataset entry. """
    flat_data = {}

    for col in df.columns:
        # print(col)
        if pd.api.types.is_numeric_dtype(df[col]):
            # Check if there is at least one non-NaN value
            if df[col].dropna().empty:
                flat_data[col] = np.nan
            else:
                # Compute the median for numeric columns, ignoring NaNs
                median_val = df[col].median(skipna=True)
                flat_data[col] = median_val
        else:
            # Check if all non-nan values are the same for non-numeric columns
            non_nan_values = df[col].dropna().unique()
            if len(non_nan_values) == 1:
                flat_data[col] = non_nan_values[0]
            else:
                flat_data[col] = np.nan

    return pd.DataFrame([flat_data])


def EstimateIRLOSphase(cube: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Estimates the IRLOS phase using the external LIFT module that implements phase diversity.

    Parameters
    ----------
    cube : np.ndarray
        Input cube containing IRLOS data

    Returns
    -------
    Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]
        If successful, returns (OPD_subap, OPD_aperture, PSF_estim)
        If unsuccessful, returns None
    """
    try:
        # Add LIFT dependencies to the path
        LIFT_PATH = Path(project_settings["LIFT_path"])
        dependency_paths = [
            '',
            'DIP',
            'LIFT',
            'LIFT/modules',
            'experimental'
        ]

        for path in dependency_paths:
            full_path = f'{LIFT_PATH}/{path}/..'
            if full_path not in sys.path:
                sys.path.append(full_path)

        # Import the LIFT estimator function
        from LIFT_full.experimental.IRLOS_2x2_function import estimate_2x2
        return estimate_2x2(cube) # Run the estimation results

    except Exception as e:
        logging.error(f'Cannot import or use LIFT module: {e}')
        return None


#%%
def ProcessMUSEcube(
        path_raw: str | os.PathLike,
        path_cube: str | os.PathLike,
        crop: bool | tuple[slice, slice] = False,
        estimate_IRLOS_phase: bool = False,
        impaint_bad_pixels: bool = False,
        extract_spectrum: bool = False,
        wavelength_bins: int | np.ndarray | list | None = None,
        plot_spectrum: bool = False,
        fill_missing_values: bool = False,
        verbose: bool = False
    ) -> tuple[dict, str]:

    cube_name = os.path.basename(path_cube)

    hdul_raw  = fits.open(path_raw)
    hdul_cube = fits.open(path_cube)

    exposure_start = pd.to_datetime(time_from_str(hdul_cube[0].header['DATE-OBS'])).tz_localize('UTC')
    exposure_end   = pd.to_datetime(exposure_start + datetime.timedelta(seconds=hdul_cube[0].header['EXPTIME']))

    if verbose: print(f'>>>>> Getting IRLOS data...')
    IRLOS_cube, win = GetIRLOScube(hdul_raw, verbose)
    IRLOS_data_df   = GetIRLOSdata(hdul_raw,  hdul_cube, exposure_start, exposure_end, IRLOS_cube, verbose)
    LGS_data_df     = GetLGSdata  (hdul_cube, exposure_start, exposure_end, fill_missing_values, verbose)

    if win is not None:
        IRLOS_data_df['window'] = win

    if verbose: print(f'>>>>> Reading data from reduced MUSE spectral cube...')
    MUSE_images, MUSE_data_df, spectral_info = GetSpectralCubeAndHeaderData(
        hdul_cube,
        show_plots = plot_spectrum,
        crop_cube  = crop,
        extract_spectrum = extract_spectrum,
        impaint = impaint_bad_pixels,
        wvl_bins = wavelength_bins,
        verbose = verbose
    )
    if verbose: print(f'>>>>> Reading data from raw MUSE file ...')
    Cn2_data_df, atm_data_df, asm_data_df   = GetRawHeaderData(hdul_raw)
    if verbose: print(f'>>>>> Getting data from ESO archive...')
    asm_df, massdimm_df, dimm_df, slodar_df = FetchFromESOarchive(exposure_start, exposure_end, minutes_delta=1)

    hdul_cube.close()
    hdul_raw.close()

    # Estimate the IRLOS phasecube from 2x2 PSFs
    OPD_subap, OPD_aperture, PSF_estim = (None,)*3
    if IRLOS_cube is not None and estimate_IRLOS_phase:
        if verbose: print(f'>>>>> Estimating IRLOS phase via phase diversity...')
        res = EstimateIRLOSphase(IRLOS_cube)
        if res is not None:
            OPD_subap, OPD_aperture, PSF_estim = res
            OPD_subap = OPD_subap.astype(np.float32)
            OPD_aperture = OPD_aperture.astype(np.float32)
            PSF_estim = PSF_estim.astype(np.float32)

    IRLOS_phase_data = {
        'OPD per subap': OPD_subap,
        'OPD aperture':  OPD_aperture,
        'PSF estimated': PSF_estim
    }

    if verbose: print(f'>>>>> Packing data...')

    # Create a flat DataFrame with temporal dimension compressed
    all_df = pd.concat([
        IRLOS_data_df, LGS_data_df, MUSE_data_df, Cn2_data_df, atm_data_df,
        asm_data_df, asm_df, massdimm_df, dimm_df, slodar_df
    ])
    all_df.sort_index(inplace=True)

    flat_df = create_flat_dataframe(all_df)
    flat_df.insert(0, 'time', exposure_start)
    flat_df.insert(0, 'name', cube_name)

    MUSE_images['IRLOS cube'] = IRLOS_cube

    data_store = {
        'images': MUSE_images,
        'IRLOS data': IRLOS_data_df,
        'IRLOS phases': IRLOS_phase_data,
        'LGS data': LGS_data_df,
        'MUSE header data': MUSE_data_df,
        'Raw Cn2 data': Cn2_data_df,
        'Raw atm data': atm_data_df,
        'Raw ASM data': asm_data_df,
        'ASM data': asm_df,
        'MASS-DIMM data': massdimm_df,
        'DIMM data': dimm_df,
        'SLODAR data': slodar_df,
        'All data': flat_df,
        'spectral data': spectral_info,
    }
    
    print(f'Success!')
    
    return data_store, cube_name


def LoadCachedDataMUSE(raw_path, cube_path, cache_path, save_cache=True, device=default_device, verbose=False):
    """
    This function prepares the data to be understandable by the PSF model. It bins the NFM cube and
    associates the necessary reduced telemetry data.

    The full-resolution DATA and STAT extensions are read directly from the
    MUSE cube. STAT contains the per-voxel variance (not standard deviation).
    """
    with fits.open(cube_path) as cube_fits:
        try:
            data_hdu = cube_fits['DATA']
        except KeyError:
            # Retain compatibility with cubes whose DATA extension is unnamed.
            data_hdu = cube_fits[1]

        try:
            stat_hdu = cube_fits['STAT']
        except KeyError as exc:
            raise ValueError(
                f"MUSE cube '{cube_path}' does not contain a STAT variance extension."
            ) from exc

        # Make writable, in-memory copies before closing the FITS file. Astropy
        # may otherwise return memory-mapped arrays backed by the closed HDUList.
        # Explicit float32 conversion also changes FITS' big-endian arrays to
        # native byte order, which torch.from_numpy requires.
        cube_full = np.array(data_hdu.data, dtype=np.float32, copy=True)
        cube_stat = np.array(stat_hdu.data, dtype=np.float32, copy=True)
        stat_unit = stat_hdu.header.get('BUNIT')

    if cube_stat.shape != cube_full.shape:
        raise ValueError(
            f"MUSE DATA and STAT shapes differ: {cube_full.shape} != {cube_stat.shape}."
        )

    # Compute the mask of valid pixels
    nan_mask = np.abs(np.nansum(cube_full, axis=0)) < 1e-12
    nan_mask = binary_dilation(nan_mask, iterations=2, )
    valid_mask = ~nan_mask
    # Remove invalid values. Bad MUSE voxels are represented by NaNs in both
    # DATA and STAT; masked variance is zero so it cannot contribute later.
    np.nan_to_num(cube_full, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.nan_to_num(cube_stat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    cube_full *= valid_mask[np.newaxis, :, :]
    cube_stat *= valid_mask[np.newaxis, :, :]

    valid_mask = torch.tensor(valid_mask, dtype=default_torch_type, device=device).unsqueeze(0)

    if os.path.exists(cache_path):
        if verbose: print('Loading existing cached data cube...')
        with open(cache_path, 'rb') as f:
            data_cache = pickle.load(f)
    else:
        if verbose: print('Generating new cached data cube...')

        # Check if the folder exists, if not, create it
        if not os.path.exists(os.path.dirname(cache_path)):
            os.makedirs(os.path.dirname(cache_path))
            if verbose:
                print(f"Folder '{os.path.dirname(cache_path)}' created.")

        data_cache, _ = ProcessMUSEcube(
            path_raw  = raw_path,
            path_cube = cube_path,
            crop = False,
            estimate_IRLOS_phase = False,
            impaint_bad_pixels = False,
            extract_spectrum = False,
            plot_spectrum = False,
            fill_missing_values = True,
            verbose = verbose
        )
    
    # Compute wavelength data
    #TODO: fix uneven Δλ division!
    λ_min, λ_max, Δλ_full = data_cache['spectral data']['wvl range']
    λ_bins = data_cache['spectral data']['wvl bins'] # boundaries of the λ bins
    Δλ_binned = np.concatenate([np.diff(λ_bins[λ_bins < 589]), np.diff(λ_bins[λ_bins > 589])])
    λ_binned = data_cache['spectral data']['wvls binned'] # nm, center of the λ bins

    # if hasattr(λ_max, 'item'): λ_max = λ_max.item()

    λ_full = np.linspace(λ_min, λ_max, np.round( (λ_max-λ_min)/Δλ_full + 1 ).astype('int'))
    assert len(λ_full) == cube_full.shape[0]

    # Spectrally binned MUSE NFM cube
    cube_binned = torch.tensor(data_cache['images']['cube'], dtype=default_torch_type, device=device)
    cube_binned = cube_binned.squeeze() * valid_mask
    # Every slice of the binned cube is the sum of the full cube over the channels of its bin (GetSpectralCubeAndHeaderData). Each slice
    # is normalized to the exact sum of the full cube over these channels: a factor of 1 for such caches, the right scale for caches binned
    # with another convention. A single factor matching the white-light maxima of both cubes instead counted the channels outside the
    # bins (the ends of the spectrum, the edges of the Na-notch bin) and made every slice ~1.7 % too bright.
    edges = spectral_bin_edges(λ_bins, λ_full)
    if len(edges) == cube_binned.shape[0]:
        channel_totals = cube_full.sum(axis=(1, 2), dtype=np.float64) # the valid mask is already applied to cube_full
        bin_totals     = np.array([channel_totals[a:b].sum() for a, b in edges])
        cache_totals   = cube_binned.sum(dim=(-2, -1)).double().cpu().numpy()
        scale = np.where(cache_totals > 0, bin_totals / np.where(cache_totals > 0, cache_totals, 1.0), 1.0)
        if verbose and np.abs(scale - 1).max() > 1e-3:
            print(f"Binned slices rescaled to the full cube over their channels (cache of another convention): x{scale.min():.4g} .. x{scale.max():.4g}")
        cube_binned = cube_binned * torch.tensor(scale, dtype=cube_binned.dtype, device=cube_binned.device).view(-1, 1, 1)
    else:
        print(f"Warning: {cube_binned.shape[0]} binned slices for {len(edges)} bins: the binned cube is scaled to the full one by the white-light maxima.")
        cube_binned = cube_binned * (cube_full.sum(axis=0).max() / cube_binned.sum(axis=0).max())

    # Extract config file and update it
    model_config = InitNFMConfig(data_cache, cube_binned, device=device, convert_config=True, plotting=False)
    cube_binned = cube_binned.squeeze()

    model_config['NumberSources'] = 1 # Placeholder value
    # The bigger size of initialized PSF is needed to extract the flux loss due to cropping to the box_size later
    model_config['sensor_science']['FieldOfView'] = 111 # Placeholder value

    spectral_info = {
        "λ_binned":  λ_binned, # [nm]
        "λ_bins":    λ_bins,   # [nm]
        "λ_full":    λ_full, # [nm]
        "Δλ_binned": Δλ_binned,
        "Δλ_full":   Δλ_full,
        "stat_unit": stat_unit
    }

    if save_cache:
        try:
            with open(cache_path, 'wb') as handle:
                pickle.dump(data_cache, handle, protocol=pickle.HIGHEST_PROTOCOL)

        except Exception as e:
            print(f'Error: {e}')

    spectral_cubes = {
        "cube_full":   cube_full,   # this one contains all spectral slices
        "cube_stat":   cube_stat,   # per-voxel variance from the FITS STAT extension
        "cube_binned": cube_binned, # this one contains 7 avg. spectral slices out of 14 pre-computed spectral bins (will be changed)
        "mask":        valid_mask   # this one contains the mask of the data cube
    }
    return spectral_cubes, spectral_info, data_cache, model_config


def process_AOF_Cn2_profile(Cn2_alt, Cn2_frac, median_Cn2_alts):
    """ Small utility function to process the AOF Cn2 profile data """
    # Create writable copies to avoid read-only array errors
    Cn2_alt = Cn2_alt.copy()
    Cn2_frac = Cn2_frac.copy()
    
    # Remove unphysical values
    Cn2_alt [Cn2_alt > 100]     = np.nan
    Cn2_alt [Cn2_alt < 1e-12]   = np.nan
    Cn2_frac[Cn2_frac > 1]      = np.nan
    Cn2_frac[Cn2_frac < 1e-12]  = np.nan
    Cn2_alt[-1] = np.nan if Cn2_alt[-1] < 1e-12 else Cn2_alt[-1]

    # Replace NaN values with median ones
    nan_mask_alt = np.isnan(Cn2_alt)
    Cn2_alt[nan_mask_alt] = median_Cn2_alts[nan_mask_alt]

    # make sure all altitudes are increasing
    for i in range(1,8):
        Cn2_alt[i] = np.maximum(Cn2_alt[i], Cn2_alt[i-1])

    nan_mask_frac = np.isnan(Cn2_frac)
    
    # Filter out Cn² weights below 5 km that are too low
    for i in range(1, 8):
        if Cn2_alt[i] < 5.0 and np.abs(Cn2_frac[i]) < 1e-2:
            nan_mask_frac[i] = True
            
    # Cn2_frac[nan_mask_frac] = 0.0
    # Filter out layers with NaN-valued Cn² weights
    Cn2_frac = Cn2_frac[~nan_mask_frac]
    Cn2_alt  = Cn2_alt [~nan_mask_frac]
    
    Cn2_frac = Cn2_frac / Cn2_frac.sum() # Renormalize
    
    return Cn2_alt, Cn2_frac


def _pad_Cn2_to_n_layers(Cn2_alt, Cn2_frac, n_layers, median_Cn2_alts):
    """
    If fewer than n_layers data points are available for K-means, pad with
    zero-weight layers placed at the closest-greater altitudes taken from the
    median profile so that KMeans always receives at least n_layers samples.
    """
    n_present = len(Cn2_alt)
    if n_present >= n_layers:
        return Cn2_alt, Cn2_frac

    n_pad    = n_layers - n_present
    last_alt = Cn2_alt[-1] if n_present > 0 else 0.0

    # Pick the n_pad smallest median altitudes that exceed the last present altitude
    candidates = np.sort(median_Cn2_alts[median_Cn2_alts > last_alt])
    pad_alts   = candidates[:n_pad]

    # Fallback: if median profile has no greater altitudes, space linearly
    if len(pad_alts) < n_pad:
        start    = (pad_alts[-1] if len(pad_alts) else last_alt) + 3.0
        extra    = np.arange(n_pad - len(pad_alts)) * 3.0 + start
        pad_alts = np.concatenate([pad_alts, extra])

    Cn2_alt  = np.concatenate([Cn2_alt,  pad_alts])
    Cn2_frac = np.concatenate([Cn2_frac, np.ones(n_pad)*1e-2])
    Cn2_frac = Cn2_frac / Cn2_frac.sum()  # renormalize to keep sum = 1

    return Cn2_alt, Cn2_frac


def InitNFMConfig(sample, PSF_data=None, wvl_ids=None, device=default_device, convert_config=True, plotting=False, Cn2_binning=None):
    """
    Specialized routine for loading configs for the cached MUSE NFM data samples.
    It largely overloads the standard config creation routine from the ConfigManager class and tailors it to MUSE NFM PSF data format.
    Cn2_binning: 'kmeans' or 'grid' reduction of the AOF Cn2 profile (CN2_BINNING by default).
    """
    Cn2_binning = Cn2_binning or CN2_BINNING
    if PSF_data is None:
        PSF_data = sample['images']['cube']
        
    FoV_science = int(PSF_data.shape[-1])
    # N_wvl_PSF   = int(PSF_data.shape[0] if PSF_data.ndim == 3 else PSF_data.shape[1])

    wvls_ = (sample['spectral data']['wvls binned']*1e-9).tolist()
    wvls  = wvls_ if wvl_ids is None else np.array([wvls_[i] for i in wvl_ids])


    # >>>>>>> Load the default MUSE NFM config file
    config_manager = ConfigManager()
    config_dict = config_manager.Load(DATA_FOLDER / 'parameter_files/muse_ltao.ini')

    if Cn2_binning == 'grid':
        # >>>>>>> Cn2 profile: the 8 AOF layers repaired and reprojected onto the fixed layers of the grid, the same altitudes for all samples
        # (data_processing.Cn2_profile.Cn2Grid). The same reduction gives the Cn2_grid_* telemetry features of the calibrator, so the
        # weights it predicts refer to the layers of this config. Samples without a usable profile get the median grid profile.
        Cn2_grid = load_Cn2_grid()
        try:
            if sample.get('Raw Cn2 data') is None:
                raise ValueError("No raw Cn2 data recorded")
            Cn2_alt  = np.array([sample['All data'][f'ALT{i}'].item()          for i in range(1, 9)], dtype=float)
            Cn2_frac = np.array([sample['All data'][f'CN2_FRAC_ALT{i}'].item() for i in range(1, 9)], dtype=float)
        except (KeyError, ValueError, AttributeError) as e:
            print(f"Warning: Cn2 profile data is missing ({e}). Using the median profile.")
            Cn2_alt, Cn2_frac = np.full(8, np.nan), np.full(8, np.nan)

        Cn2_alt_rep, Cn2_frac_rep, n_repaired, valid = Cn2_grid.repair(Cn2_alt[None, :], Cn2_frac[None, :])
        if not valid[0] and np.isfinite(Cn2_frac).any():
            print("Warning: Cn2 profile data is invalid. Using the median profile.")
        Cn2_frac_binned = Cn2_grid.to_grid(Cn2_alt_rep, Cn2_frac_rep)[0] if valid[0] else Cn2_grid.median_fracs.copy()
        Cn2_alt_binned  = Cn2_grid.nodes.copy() # [km]

        if plotting:
            if valid[0]:
                plt.plot(Cn2_frac_rep[0], Cn2_alt_rep[0], 'o-', label='AOF Cn2 profile (repaired)')
            plt.plot(Cn2_grid.median_fracs, Cn2_grid.nodes, '--', alpha=0.5, label='Median grid profile')
            plt.plot(Cn2_frac_binned, Cn2_alt_binned, 'o--', label='Model layers')
            plt.xlim(-0.01, 1)
            plt.ylim(0, 30)
            plt.xlabel('Cn2 Fraction')
            plt.ylabel('Altitude (km)')
            plt.title(f'AOF Cn2 profile')
            plt.legend()
            plt.show()

    else: # weighted K-means into 3 layers with free altitudes
        # >>>>>>> Compute simplified Cn2 profile
        # Median Cn2 profile of the calibrator bundle as a fallback
        median_Cn2_alts, median_Cn2_fracs = load_median_Cn2_profile()

        try:
            # Attempt to extract the profile from the sample data
            if sample.get('Raw Cn2 data') is None:
                raise ValueError("No raw Cn2 data recorded")
        
            Cn2_alt  = np.array([sample['All data'][f'ALT{i}'].item()          for i in range(1, 9)])
            Cn2_frac = np.array([sample['All data'][f'CN2_FRAC_ALT{i}'].item() for i in range(1, 9)])

            # Check for invalid data (all NaNs)
            if np.all(np.isnan(Cn2_alt)) or np.all(np.isnan(Cn2_frac)):
                raise ValueError("Recorded Cn2 data consists of NaNs")

            Cn2_alt, Cn2_frac = process_AOF_Cn2_profile(Cn2_alt, Cn2_frac, median_Cn2_alts)
            # Check if there is a layer with weight close to one (unphysical)
            if np.isclose(Cn2_frac, 1.0, atol=1e-6).any():
                raise ValueError("Recorded Cn2 data contains unphysical layer with weight close to one")
        
        except (KeyError, ValueError, AttributeError) as e:
            print(f"Warning: Cn2 profile data is missing or invalid ({e}). Using median profile.")
            Cn2_alt, Cn2_frac = median_Cn2_alts, median_Cn2_fracs

        N_simplified_layers = 3

        Cn2_alt, Cn2_frac = _pad_Cn2_to_n_layers(Cn2_alt, Cn2_frac, N_simplified_layers, median_Cn2_alts)
        Cn2_alt_binned, Cn2_frac_binned = recompute_Cn2_Kmeans(Cn2_alt, Cn2_frac, n_layers=N_simplified_layers, enforce_0_GL=True, min_separation=3.0)

        if plotting:
            plt.plot(Cn2_frac, Cn2_alt, 'o-')
            plt.plot(median_Cn2_fracs, median_Cn2_alts, '--', alpha=0.5, label='Median Cn2 profile')
            plt.plot(Cn2_frac_binned,  Cn2_alt_binned,  'o--', label='Binned Cn2 profile')
            plt.xlim(-0.01, 1)
            plt.ylim(0, 30)
            plt.xlabel('Cn2 Fraction')
            plt.ylabel('Altitude (km)')
            plt.title(f'AOF Cn2 profile')
            plt.legend()
            plt.show()

    # >>>>>>> Modify the rest of the config according to the data for the sample
    # Cn2-related data
    config_dict['atmosphere']['Cn2Heights']    = [(Cn2_alt_binned*1e3).tolist()]  # convert to [m]
    config_dict['atmosphere']['Cn2Weights']    = [Cn2_frac_binned.tolist()]
    config_dict['atmosphere']['WindSpeed']     = [[sample['MUSE header data']['Wind speed (header)'].item()] + [0.0]*(len(Cn2_alt_binned)-1)]
    config_dict['atmosphere']['WindDirection'] = [[sample['MUSE header data']['Wind dir (header)'].item()]   + [0.0]*(len(Cn2_alt_binned)-1)]

    config_dict['telescope']['TelescopeDiameter'] = 8.0
    config_dict['telescope']['ZenithAngle'] = [90.0 - sample['MUSE header data']['Tel. altitude'].item()]
    config_dict['telescope']['Azimuth']     = [sample['MUSE header data']['Tel. azimuth'].item()]
    
    if 'PupilAngle' not in config_dict['telescope']:
        config_dict['telescope']['PupilAngle'] = 0.0
    else:
        try:
            config_dict['telescope']['PupilAngle'] = sample['All data']['Pupil angle'].item()
        except (KeyError, TypeError):
            config_dict['telescope']['PupilAngle'] = 0.0
    
    if sample['Raw Cn2 data'] is not None:
        config_dict['atmosphere']['L0']  = [sample['All data']['L0Tot'].item()]
    else:
        config_dict['atmosphere']['L0']  = [config_dict['atmosphere']['L0']]
                
    config_dict['atmosphere']['Seeing'] = [sample['MUSE header data']['Seeing (header)'].item()]

    config_dict['sources_science']['Wavelength'] = wvls

    config_dict['sources_LO']['Wavelength'] = (1215 + 1625)/2.0 * 1e-9 # Mean approx. wavelengths of IRLOS between J and H
    config_dict['sources_HO']['Zenith']     = [[10.,]*4] # [arcsec], LGSs angular separation from on-axis
    
    config_dict['sensor_science']['PixelScale']  = sample['MUSE header data']['Pixel scale (science)'].item()
    config_dict['sensor_science']['FieldOfView'] = FoV_science

    try:
        LGS_ph = np.array([sample['All data'][f'LGS{i} photons, [photons/m^2/s]'].item() / 1240e3 for i in range(1,5)])
        LGS_ph[LGS_ph < 1] = np.mean(LGS_ph)
        LGS_ph = [LGS_ph.tolist()]
    except:
        LGS_ph = [[2000,]*4]
        
    config_dict['sensor_HO']['NumberPhotons'] = LGS_ph
    config_dict['sensor_HO']['ClockRate']     = np.mean([config_dict['sensor_HO']['ClockRate']])

    IRLOS_ph_per_subap_per_frame = sample['IRLOS data']['IRLOS photons (cube), [photons/s/m^2]'].item()
    if IRLOS_ph_per_subap_per_frame is not None:
        IRLOS_ph_per_subap_per_frame /= sample['IRLOS data']['frequency'].item() / 4

    config_dict['sensor_LO']['PixelScale']    = sample['IRLOS data']['plate scale, [mas/pix]'].item()
    config_dict['sensor_LO']['NumberPhotons'] = [IRLOS_ph_per_subap_per_frame]
    config_dict['sensor_LO']['SigmaRON']      = float(sample['IRLOS data']['RON, [e-]'].item())
    config_dict['sensor_LO']['Gain']          = [sample['IRLOS data']['gain'].item()]

    config_dict['RTC']['SensorFrameRate_LO'] = [sample['IRLOS data']['frequency'].item()]
    config_dict['RTC']['SensorFrameRate_HO'] = [config_dict['RTC']['SensorFrameRate_HO']]

    config_dict['RTC']['LoopDelaySteps_HO']  = [config_dict['RTC']['LoopDelaySteps_HO']]
    config_dict['RTC']['LoopGain_HO']        = [config_dict['RTC']['LoopGain_HO']]

    # config_file['DM']['DmPitchs'] = [config_file['DM']['DmPitchs'][0]*1.25]
    config_dict['DM']['DmPitchs'][0] = 0.22
        
    # >>>>>>> Finalize the config file
    config_dict = config_manager.wrap_scalars_to_lists(config_dict)
    config_dict = config_manager.ensure_dimensions(config_dict, N_src=1) # Config for a single given source
    
    if convert_config:
        config_manager.Convert(config_dict, framework='pytorch', device=device)
    else:
        config_manager.Convert(config_dict, framework='list') # for later storing in the file

    return config_dict


def RotatePSF(PSF_data, angle):
    if isinstance(PSF_data, torch.Tensor):
        PSF_data_ = PSF_data.cpu().numpy()
        torch_flag = True
    else:
        PSF_data_ = PSF_data
        torch_flag = False

    PSF_data_rotated = np.zeros_like(PSF_data_)
    
    for i in range(PSF_data_.shape[0]):
        PSF_data_rotated[i,...] = rotate(PSF_data_[i,...], angle, reshape=False)
    
    if torch_flag:
        PSF_data_rotated = torch.tensor(PSF_data_rotated, dtype=default_torch_type).unsqueeze(0).to(PSF_data.device)
        
    return PSF_data_rotated


# %%
def filter_dataframe(df: pd.DataFrame) -> pd.DataFrame:
     
    df.loc[df['SLODAR_FRACGL_300'] < 1e-12, 'SLODAR_FRACGL_300'] = np.nan
    df.loc[df['SLODAR_FRACGL_500'] < 1e-12, 'SLODAR_FRACGL_500'] = np.nan
    df.loc[df['SLODAR_TOTAL_CN2']  < 1e-12, 'SLODAR_TOTAL_CN2'] = np.nan
    df.loc[df['IA_FWHM'] > 5, 'IA_FWHM'] = np.nan
    df.loc[df['ASM_RFLRMS'] > 0.25, 'ASM_RFLRMS'] = np.nan
    df.loc[df['Strehl (header)'] < 0.01, 'Strehl (header)'] = np.nan
    df.loc[df['LGS3 flux, [ADU/frame]'] < 1e-12, 'LGS3 flux, [ADU/frame]'] = np.nan #LGS3 was down for a while
    df.loc[df['LGS3 photons, [photons/m^2/s]'] < 1e-12, 'LGS3 photons, [photons/m^2/s]'] = np.nan
    df.loc[df['IRLOS photons, [photons/s/m^2]'] < 1e-12, 'IRLOS photons, [photons/s/m^2]'] = np.nan

    for i in range(1, 9):
        entry = f'ALT{i}'
        df.loc[df[entry] > 100, entry] = np.nan
        df.loc[df[entry] < 1e-16, entry] = np.nan
        

        entry = f'L0_ALT{i}'
        df.loc[df[entry] > 100, entry] = np.nan
        df.loc[df[entry] < 0, entry] = np.nan

        entry = f'CN2_FRAC_ALT{i}'
        df.loc[df[entry] >= 1, entry] = np.nan
        # df.loc[df[entry] < 1e-10, entry] = np.nan
        df.loc[df[entry] < 0, entry] = np.nan

        entry = f'CN2_ALT{i}'
        # df.loc[df[entry] > 1e-11, entry] = np.nan
        df.loc[df[entry] > 1e-10, entry] = np.nan
        df.loc[df[entry] < 1e-16, entry] = np.nan


    for i in range(0, 7):
        entry = f'MASS_TURB{i}'
        df.loc[df[entry] < 1e-16, entry] = np.nan

    for i in range(1, 5):   
        entry = f'LGS{i}_STREHL'
        df.loc[df[entry] < 0.01, entry] = np.nan
        
        entry = f'LGS{i}_L0'
        df.loc[df[entry] > 500, entry] = np.nan
        
        df.loc[df[entry:=f'AOS.LGS{i}.SLOPERMSX'] < 1e-9, entry] = np.nan
        df.loc[df[entry:=f'AOS.LGS{i}.SLOPERMSY'] < 1e-9, entry] = np.nan
        df.loc[df[entry:=f'LGS{i}_TURVAR_TOT'] < 1e-9, entry] = np.nan
        df.loc[df[entry:=f'LGS{i}_TUR_GND'] < 1e-9, entry] = np.nan
    
    df = df.replace([np.inf, -np.inf], np.nan)

    # numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns

    # # Handle each numeric column
    # for col in numeric_cols:
    #     # Skip columns that are mostly NaN
    #     if df[col].isna().sum() > 0.8 * len(df):
    #         continue

    #     # Calculate mean and std, ignoring NaN values
    #     mean_val = df[col].mean(skipna=True)
    #     std_val = df[col].std(skipna=True)

    #     # Skip if std is zero or NaN
    #     if std_val == 0 or pd.isna(std_val):
    #         continue

    #     # Identify outliers (5-sigma threshold)
    #     upper_bound = mean_val + 3 * std_val
    #     lower_bound = mean_val - 3 * std_val

    #     # Replace outliers with NaN
    #     df.loc[(df[col] > upper_bound) | (df[col] < lower_bound), col] = np.nan

    return df


def compute_mass_turb_statistics(df: pd.DataFrame) -> pd.DataFrame:
    turb_df = df[[f'MASS_TURB{i}' for i in range(0,7)]].copy()
    turb_df['ground_layer'] = turb_df['MASS_TURB0']
    turb_df['upper_layers'] = turb_df[[f'MASS_TURB{i}' for i in range(1,7)]].sum(axis=1, skipna=True)
    
    turb_df['MASS_TURB total'] = turb_df['ground_layer'] + turb_df['upper_layers']
    turb_df['MASS_TURB ratio'] = turb_df['ground_layer'] / turb_df['MASS_TURB total']
    
    df['MASS_TURB total'] = turb_df['MASS_TURB total'].copy()
    df.loc[df['MASS_TURB total'] < 1e-16, 'MASS_TURB total'] = np.nan
    df['MASS_TURB ratio'] = turb_df['MASS_TURB ratio'].copy()
    return df


def load_Cn2_grid() -> Cn2Grid:
    """Fixed Cn2 grid of the MUSE NFM dataset, from the calibrator bundle (see NFM_bundle; 'grid' binning only)."""
    return load_bundle_Cn2_grid()


def raw_Cn2_profiles(df: pd.DataFrame):
    """Raw AOF profiles of a telemetry dataframe: altitudes [N, 8] in [km] and fractions [N, 8], NaN where the columns are missing."""
    alts  = np.column_stack([df[c].to_numpy(float) if c in df else np.full(len(df), np.nan) for c in ALT_COLS])
    fracs = np.column_stack([df[c].to_numpy(float) if c in df else np.full(len(df), np.nan) for c in FRAC_COLS])
    return alts, fracs


def compute_Cn2_grid_features(df: pd.DataFrame, grid: Cn2Grid | None = None) -> pd.DataFrame:
    """
    Cn2 profile features of the calibrator: the weights of the repaired profile reprojected onto the fixed layers of the grid
    (Cn2_grid_1..N, summing to 1, the Cn2 profile of the configs). Missing profiles stay NaN and are imputed with the rest of the
    telemetry. The grid of the distributed bundle unless given (e.g. the one of another bundle).
    """
    grid = grid or load_Cn2_grid()
    weights, _, _ = grid.process(*raw_Cn2_profiles(df))

    df = df.copy()
    for k, name in enumerate(grid.feature_names):
        df[name] = weights[:, k]
    return df


def compute_fraction_below_layer(df: pd.DataFrame, h_GL: float = 2000, repaired: bool = False, grid: Cn2Grid | None = None) -> pd.DataFrame:
    """Fraction of the Cn2 profile below h_GL [m]; from the raw AOF layers (as before 2026-10-13) or from the repaired profile."""
    if repaired:
        grid = grid or load_Cn2_grid()
        alts, fracs, _, _ = grid.repair(*raw_Cn2_profiles(df))
        df = df.copy()
        df[f'Cn2 fraction below {h_GL}m'] = grid.fraction_below(alts, fracs, h_GL / 1000.0)
        return df

    GL_fracs = []

    for j in range(len(df)):
        Cn2_weights = np.array([df.iloc[j][f'CN2_FRAC_ALT{i}'] for i in range(1, 9)])

        if not np.isnan(Cn2_weights).all():
            altitudes = np.array([df.iloc[j][f'ALT{i}'] for i in range(1, 9)]) * 1000 # Convert altitudes to meters
            Cn2_weights_GL = Cn2_weights[altitudes < h_GL] # Select values below threshold
            GL_frac = np.nansum(Cn2_weights_GL)
            
            if GL_frac > 1.0+1e-10 or GL_frac < 0.0:  # Sanity check
                GL_frac = np.nan

            GL_fracs.append(GL_frac)
        else:
            GL_fracs.append(np.nan)

    df = df.copy()
    df[f'Cn2 fraction below {h_GL}m'] = GL_fracs
    return df


def recompute_simplified_Cn2(df: pd.DataFrame, n_layers: int, median_Cn2_profile: dict | None = None) -> pd.DataFrame:
    # The median Cn2 profile (the 'median_Cn2_profile' entry of a calibrator bundle, by default the distributed one) as a fallback
    median_Cn2_alts, median_Cn2_fracs = load_median_Cn2_profile(median_Cn2_profile)

    # Retrieve Cn2 profile for each sample
    Cn2_alts  = df[[f'ALT{i}' for i in range(1, 9)]].values
    Cn2_fracs = df[[f'CN2_FRAC_ALT{i}' for i in range(1, 9)]].values
    
    Cn2_alts_binned, Cn2_fracs_binned = [], []
    
    for i in range(len(df)):
        Cn2_alt_sample  = Cn2_alts[i]
        Cn2_frac_sample = Cn2_fracs[i]
        
        # Check for invalid data (all NaNs)
        if np.all(np.isnan(Cn2_alt_sample)) or np.all(np.isnan(Cn2_frac_sample)):
            # Cn2_alt_sample, Cn2_frac_sample = median_Cn2_alts, median_Cn2_fracs
            Cn2_alt_binned_sample  = np.full(n_layers, np.nan)
            Cn2_frac_binned_sample = np.full(n_layers, np.nan)
        else:
            Cn2_alt_sample, Cn2_frac_sample = process_AOF_Cn2_profile(Cn2_alt_sample, Cn2_frac_sample, median_Cn2_alts)
            Cn2_alt_sample, Cn2_frac_sample = _pad_Cn2_to_n_layers(Cn2_alt_sample, Cn2_frac_sample, n_layers, median_Cn2_alts)
            Cn2_alt_binned_sample, Cn2_frac_binned_sample = recompute_Cn2_Kmeans(Cn2_alt_sample, Cn2_frac_sample, n_layers=n_layers, enforce_0_GL=True, min_separation=3.0)
        
        Cn2_alts_binned.append(Cn2_alt_binned_sample)
        Cn2_fracs_binned.append(Cn2_frac_binned_sample)
        
    Cn2_alts_binned  = np.array(Cn2_alts_binned)
    Cn2_fracs_binned = np.array(Cn2_fracs_binned)
    
    for k in range(1, n_layers): # GL is always zero, and it's weight can be computed as 1 - sum(other weights)
        df[f'Cn2_alt_binned_{k+1}']  = Cn2_alts_binned[:, k]
        df[f'Cn2_frac_binned_{k+1}'] = Cn2_fracs_binned[:, k]
    
    return df


def compute_anisoplanatic_angle(df: pd.DataFrame, repaired: bool = False, grid: Cn2Grid | None = None) -> pd.DataFrame:
    df = df.copy()

    if repaired: # repaired profile (NaN rows for the samples without one)
        h_km, w = (grid or load_Cn2_grid()).repair(*raw_Cn2_profiles(df))[:2]
        h_m     = 1000.0 * h_km
    else:
        w     = df[[f'CN2_FRAC_ALT{i}' for i in range(1, 9)]].values
        h_km  = df[[f'ALT{i}' for i in range(1, 9)]].values
        h_m   = 1000.0 * h_km

    # Effective height for anisoplanatism (h^(5/3) moment)
    h_eff = (np.nansum(w * (h_m ** (5/3)), axis=1) / np.nansum(w, axis=1)) ** (3/5)
    # df['h_eff'] = h_eff

    r0 = df['r0Tot']  # make sure: meters, referenced at zenith

    zeta = np.deg2rad(90.0 - df['Tel. altitude'])  # zenith angle
    theta0_rad = 0.314 * r0 / h_eff
    theta0_rad *= np.cos(zeta)# ** (8/5)

    df['theta0'] = theta0_rad * rad2arc

    # Filter out unphysical values
    df.loc[df['theta0'] < 0.1, 'theta0']  = np.nan
    df.loc[df['theta0'] > 10.0, 'theta0'] = np.nan

    return df


# Dataset cleaning
def reduce_dataframe(df, Cn2_binning=None, Cn2_grid=None, median_Cn2_profile=None):
    """
    Telemetry features of the calibrator from the full MUSE telemetry dataframe. Cn2_binning selects the Cn2 profile features
    (CN2_BINNING by default): 'kmeans' (3-layer K-means features Cn2_alt/frac_binned_2/3) or 'grid' (weights of the fixed layers,
    see compute_Cn2_grid_features). Cn2_grid / median_Cn2_profile: those of a calibrator bundle, the ones of the distributed bundle by default.
    """
    Cn2_binning = Cn2_binning or CN2_BINNING
    if Cn2_binning not in ('grid', 'kmeans'):
        raise ValueError(f"Unknown Cn2_binning '{Cn2_binning}', expected 'grid' or 'kmeans'")
    df_ = df.copy()
    
    df_['LGS_R0']         = df_[[f'LGS{i}_R0'         for i in range(1,5)]].median(axis=1, skipna=True)
    df_['LGS_SEEING']     = df_[[f'LGS{i}_SEEING'     for i in range(1,5)]].median(axis=1, skipna=True)
    df_['LGS_STREHL']     = df_[[f'LGS{i}_SEEING'     for i in range(1,5)]].median(axis=1, skipna=True)
    df_['LGS_TURVAR_RES'] = df_[[f'LGS{i}_TURVAR_RES' for i in range(1,5)]].median(axis=1, skipna=True)
    df_['LGS_TURVAR_TOT'] = df_[[f'LGS{i}_TURVAR_TOT' for i in range(1,5)]].median(axis=1, skipna=True)
    df_['LGS_TUR_ALT']    = df_[[f'LGS{i}_TUR_ALT'    for i in range(1,5)]].median(axis=1, skipna=True)
    df_['LGS_TUR_GND']    = df_[[f'LGS{i}_TUR_GND'    for i in range(1,5)]].median(axis=1, skipna=True)
    df_['LGS_FWHM_GAIN']  = df_[[f'LGS{i}_FWHM_GAIN'  for i in range(1,5)]].median(axis=1, skipna=True)
    
    df_['LGS photons, [photons/m^2/s]'] = \
        df_[[f'LGS{i} photons, [photons/m^2/s]' for i in range(1,5)]].median(axis=1, skipna=True)
    
    for i in range(1, 5):
        df_[f'AOS.LGS{i}.SLOPERMS'] = (df_[f'AOS.LGS{i}.SLOPERMSX']**2 + df_[f'AOS.LGS{i}.SLOPERMSY']**2)**0.5
        df_[f'LGS{i}_SLOPERMS']     = (df_[f'LGS{i}_SLOPERMSX']**2 + df_[f'LGS{i}_SLOPERMSY']**2)**0.5

    df_['AOS.LGS.SLOPERMS'] = df_[[f'AOS.LGS{i}.SLOPERMS' for i in range(1, 5)]].median(axis=1, skipna=True)
    df_['LGS_SLOPERMS']     = df_[[f'LGS{i}_SLOPERMS' for i in range(1, 5)]].median(axis=1, skipna=True)
    
    df_['Pupil angle'] = df_['Pupil angle'].map(lambda x: x % 360)
    
    # Compute turbulence statistics
    df_ = compute_mass_turb_statistics(df_)
    # Compute Cn² fractions below a specified altitude in [m] (from the repaired profile in grid mode)
    df_ = compute_fraction_below_layer(df_, h_GL=2000, repaired=(Cn2_binning == 'grid'), grid=Cn2_grid)
    # Cn2 profile features
    if Cn2_binning == 'grid':
        df_ = compute_Cn2_grid_features(df_, grid=Cn2_grid)
    else:
        df_ = recompute_simplified_Cn2(df_, n_layers=3, median_Cn2_profile=median_Cn2_profile)
    # Compute anisoplanatic angle
    df_ = compute_anisoplanatic_angle(df_, repaired=(Cn2_binning == 'grid'), grid=Cn2_grid)


    entries_to_drop = [
        # These features are just collapsed to a median one instead of having (EATURE1, FEATURE2, ... FEATUREN)
        *[f'LGS{i}_R0' for i in range(1, 5)],
        *[f'LGS{i}_L0' for i in range(1, 5)],
        *[f'LGS{i}_SEEING' for i in range(1, 5)],
        *[f'LGS{i}_STREHL' for i in range(1, 5)],
        *[f'LGS{i} works'  for i in range(1, 5)],
        *[f'LGS{i} flux, [ADU/frame]' for i in range(1, 5)],
        *[f'LGS{i} photons, [photons/m^2/s]' for i in range(1, 5)],
        *[f'AOS.LGS{i}.SLOPERMSX' for i in range(1, 5)],
        *[f'AOS.LGS{i}.SLOPERMSY' for i in range(1, 5)],
        *[f'AOS.LGS{i}.SLOPERMS'  for i in range(1, 5)],
        *[f'LGS{i}_SLOPERMSX'  for i in range(1, 5)],
        *[f'LGS{i}_SLOPERMSY'  for i in range(1, 5)],
        *[f'LGS{i}_SLOPERMS'   for i in range(1, 5)],
        *[f'LGS{i}_TURVAR_RES' for i in range(1, 5)],
        *[f'LGS{i}_TURVAR_TOT' for i in range(1, 5)],
        *[f'LGS{i}_TUR_ALT'    for i in range(1, 5)],
        *[f'LGS{i}_TUR_GND'    for i in range(1, 5)],
        *[f'LGS{i}_FWHM_GAIN'  for i in range(1, 5)],
        
        *[f'CN2_FRAC_ALT{i}' for i in range(1, 9)],
        *[f'CN2_ALT{i}'      for i in range(1, 9)],
        *[f'ALT{i}'          for i in range(1, 9)],
        *[f'L0_ALT{i}'       for i in range(1, 9)],
        *[f'SLODAR_CNSQ{i}'  for i in range(2, 9)],
        *[f'MASS_TURB{i}'    for i in range(0, 7)],
        
        # These features are non-relevant or non-informative
        'Relative Flux RMS',
        'window',
        
        # These features miss most of their values
        'SLODAR_TOTAL_CN2',
        'SLODAR_FRACGL_300',
        'SLODAR_FRACGL_500',
        'ADUs (from 2x2)',
        'NGS mag',
        'NGS mag (from 2x2)',
        'Cn2 above UTs [10**(-15)m**(1/3)]',
        'Cn2 fraction below 300m',
        'Cn2 fraction below 500m',
        'Surface layer profile [10**(-15)m**(1/3)]',
        'Air Temperature at 30m [C]',
        'Seeing ["]',
        'scale',
        'AIRMASS',
        'seeingTot',
        'L0Tot',
        'r0Tot',
        'ADUs (header)',
        'NGS mag (header)',
        'Strehl (header)',
        'IRLOS photons (cube), [photons/s/m^2]',
        'IRLOS photons, [photons/s/m^2]',
        'Pixel scale (science)',
        
        # These features has strong correlaions with other ones
        'Pupil angle',
        'DIMM_SEEING',
        'Wind Speed at 30m [m/s]',
        'R0',
        'LGS_R0',
        'DIMM Seeing ["]',
        'MASS_TURB ratio',
        'ASM_WINDDIR_10',
        'ASM_WINDDIR_30',
        'ASM_WINDSPEED_10',
        'ASM_WINDSPEED_30',
        'ASM_RFLRMS',
        'Wind Direction at 30m (0/360) [deg]',
        'MASS-DIMM Cn2 fraction at ground',
        'AOS.LGS.SLOPERMS',
        'MASS-DIMM Seeing ["]',
        'MASS-DIMM Tau0 [s]',
        'Airmass',
        'IA_FWHM',
        'IA_FWHMLIN',
        'LGS_SEEING',
        'LGS_TURVAR_TOT',
        'LGS_TUR_GND',
        'plate scale, [mas/pix]',
        'conversion, [e-/ADU]',
        'RON, [e-]',
        'RA (science)',
        'DEC (science)',

        # since STD stars are usually the same stars, this feature can damage the generalization capability of the model
        'NGS RA',
        'NGS DEC',

        # These features are non-systematic
        'Filename',
        'Science target',
        'name',
        'time',
        
        # These features are non-numeric and used for labeling
        'Corrupted',
        'Good quality',
        'Bad quality',
        'Has streaks',
        'Low AO errs',
        'Medium quality',
        'Tomography error',
        'Non-point',
        'k_c mismatch',
        'k_c fraction',
        'k_c group',
    ]

    # Remove columns with specific names
    entries_to_drop_in_df = [entry for entry in entries_to_drop if entry in df_.columns]
    df_.drop(columns=entries_to_drop_in_df, inplace=True)
    
    rename_IRLOS_features = [
        'window',
        'frequency',
        'gain',
        'plate scale, [mas/pix]',
        'conversion, [e-/ADU]'
    ]
    # Rename columns for better readability
    df_ = df_.rename(columns={
        feature: f'IRLOS {feature}' for feature in rename_IRLOS_features if feature in df_.columns
    })
    
    return df_


def create_normalizing_transforms(df):
    from tiptorch.tools.normalizers import Invert, Gauss, Logify, YeoJohnson, Uniform, CreateTransformSequence, TransformSequence

    entry_data = [
        ('name', []),
        ('time', []),
        ('Filename',     []),
        ('Bad quality',  []),
        ('Corrupted',    []),
        ('Good quality', []),
        ('Has streaks',  []),
        ('Low AO errs',  []),
        ('Non-point',    []),
        ('Science target', []),
        ('Medium quality', []),
        ('k_c mismatch',   []),
        ('k_c fraction',   []),
        ('k_c group',      []),

        ('MASS_TURB',        [Logify, Gauss]),
        ('LGS_FWHM_GAIN',    [YeoJohnson, Gauss]),
        ('AOS.LGS.SLOPERMS', [YeoJohnson, Gauss]),
        ('LGS_SLOPERMS',     [YeoJohnson, Gauss]),
        ('LGS_R0',           [YeoJohnson, Gauss]),
        ('LGS_SEEING',       [YeoJohnson, Gauss]),
        ('LGS_STREHL',       [YeoJohnson, Gauss]),
        ('LGS_TURVAR_RES',   [YeoJohnson, Gauss]),
        ('LGS_TURVAR_TOT',   [YeoJohnson, Gauss]),
        ('LGS_TUR_ALT',      [YeoJohnson, Gauss]),
        ('DIMM Seeing ["]',  [YeoJohnson, Gauss]),
        ('MASS-DIMM Seeing ["]', [YeoJohnson, Gauss]),
        ('MASS-DIMM Tau0 [s]',   [YeoJohnson, Gauss]),
        ('MASS-DIMM Turb Velocity [m/s]', [YeoJohnson, Gauss]),
        ('Wind Speed at 30m [m/s]',       [YeoJohnson, Gauss]),
        ('Free Atmosphere Seeing ["]',    [YeoJohnson, Gauss]),
        ('MASS Tau0 [s]',       [YeoJohnson, Gauss]),
        ('ASM_WINDSPEED_10',    [YeoJohnson, Gauss]),
        ('ASM_WINDSPEED_30',    [YeoJohnson, Gauss]),
        ('Seeing (header)',     [YeoJohnson, Gauss]),
        ('Tau0 (header)',       [YeoJohnson, Gauss]),
        ('Wind dir (header)',   [Uniform]),
        ('Pupil angle',         [YeoJohnson, Gauss]),
        ('R0',                  [YeoJohnson, Gauss]),
        ('DIMM_SEEING',         [YeoJohnson, Gauss]),
        ('IA_FWHMLIN',          [YeoJohnson, Gauss]),
        ('IA_FWHMLINOBS',       [YeoJohnson, Gauss]),
        ('Wind speed (header)', [YeoJohnson, Gauss]),

        ('LGS_TUR_GND', [Invert, YeoJohnson, Gauss]),
        ('MASS-DIMM Cn2 fraction at ground', [Invert, YeoJohnson, Gauss]),
        ('Temperature (header)', [Invert, YeoJohnson, Gauss]),
        ('Relative Flux RMS',    [Logify, Gauss]),
        ('ASM_RFLRMS',  [Logify, Gauss]),
        ('Airmass',     [YeoJohnson, Uniform]),
        ('IRLOS photons, [photons/s/m^2]',        [Logify, Gauss]),
        # ('IRLOS photons (cube), [photons/s/m^2]', [Logify, Gauss]),

        ('Cn2 fraction below 2000m', [YeoJohnson, Uniform]),
        ('MASS_FRACGL',              [YeoJohnson, Gauss]),

        ('IA_FWHM', [Gauss]),

        ('ASM_WINDDIR_10', [Uniform]),
        ('ASM_WINDDIR_30', [Uniform]),
        ('Wind Direction at 30m (0/360) [deg]', [Uniform]),
        ('LGS1 photons, [photons/m^2/s]', [Uniform]),
        ('LGS2 photons, [photons/m^2/s]', [Uniform]),
        ('LGS3 photons, [photons/m^2/s]', [Uniform]),
        ('LGS4 photons, [photons/m^2/s]', [Uniform]),
        ('NGS mag (from ph.)', [Uniform]),
        ('RA (science)',  [Uniform]),
        ('DEC (science)', [Uniform]),
        ('Exp. time',     [Gauss]),
        ('Tel. altitude', [Uniform]),
        ('Tel. azimuth',  [Uniform]),
        ('Par. angle',    [Uniform]),
        ('Derot. angle',  [Uniform]),
        ('NGS RA',        [Uniform]),
        ('NGS DEC',       [Uniform]),
        ('window',    [Uniform]),
        ('frequency', [Uniform]),
        ('gain',      [Uniform]),
        ('plate scale, [mas/pix]', [Uniform]),
        ('conversion, [e-/ADU]',   [Uniform]),
        ('RON, [e-]', [Uniform])
    ]

    # Find transforms parameters for each entry
    df_transforms = {}
    for entry, transforms_list in entry_data:
        if entry in df.columns.values and len(transforms_list) > 0:
            print(f' -- Processing \"{entry}\"')
            df_transforms[entry] = CreateTransformSequence(entry, df, transforms_list)
            
    return df_transforms


def normalize_df(df, df_transforms, backward=False):
    df_normalized = {}

    for entry in df.columns.values:
        if entry in df_transforms:
            series = df[entry].replace([np.inf, -np.inf], np.nan)
            if backward:
                transformed_values = df_transforms[entry].inverse(series.dropna().values)
            else:
                transformed_values = df_transforms[entry].forward(series.dropna().values)
                    
            full_length_values = np.full_like(series, np.nan, dtype=np.float64)
            full_length_values[~series.isna()] = transformed_values 
            df_normalized[entry] = full_length_values   

    df_normalized = pd.DataFrame(df_normalized)
    df_normalized['ID'] = df.index
    df_normalized.set_index('ID', inplace=True)
    
    return df_normalized


# Data imputation
def impute_df(df):
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer
    from sklearn.linear_model import BayesianRidge
    from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPRegressor

    # Clone dataframe
    df_imputed = df.copy()

    # Delete non-numeric string columns
    # df_imputed = df_imputed.select_dtypes(exclude=['object'])
    # df_imputed = df_imputed.select_dtypes(exclude=['bool'])

    droppies_for_imputter = [
        # 'RA (science)',
        # 'DEC (science)',
        # 'Tel. altitude',
        # 'Tel. azimuth',
        # 'NGS RA',
        # 'NGS DEC',
        # 'NGS mag (from ph.)' # delete to restore later
    ]

    # Change scaling
    # for i in range(1, 5):
    #     df_imputed[f'LGS{i} photons, [photons/m^2/s]'] /= 1e9
        
    # df_imputed['MASS_TURB'] *= 1e13
    # df_imputed['IRLOS photons, [photons/s/m^2]'] /= 1e4
    # df_imputed['IRLOS photons (cube), [photons/s/m^2]'] /= 1e4

    if len(droppies_for_imputter) > 0:
        df_imputed.drop(columns=droppies_for_imputter, inplace=True)

    df_imputed.replace([np.inf, -np.inf], np.nan, inplace=True)

    # scaler_imputer = StandardScaler()
    # df_imputed_data = scaler_imputer.fit_transform(df_imputed)
    # df_imputed = pd.DataFrame(df_imputed_data, columns=df_imputed.columns)

    # plot_data_filling(df_imputed)

    #%
    # imputer = IterativeImputer(estimator=BayesianRidge(), random_state=0, max_iter=200, verbose=2)
    # imputer = IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, n_jobs=16), max_iter=15, random_state=0, verbose=2)

    imputer = IterativeImputer(
        estimator = ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=16),
        random_state = 42, 
        max_iter = 7,
        verbose = 2)

    imputed_data = imputer.fit_transform(df_imputed)
    df_imputed = pd.DataFrame(imputed_data, columns=df_imputed.columns)

    #%
    df_out = df.copy()

    # Copy missing values back to the original DataFrame
    for col in df_imputed.columns:
        df_out[col] = df_imputed[col]

    # df_out['NGS mag (from ph.)'] = GetJmag(df_out['IRLOS photons, [photons/s/m^2]'])
    return imputer, df_out
