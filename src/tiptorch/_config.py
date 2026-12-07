#%%
import os
import sys
import json
import shutil
import torch
import numpy as np
from pathlib import Path
import warnings
import logging
import platform
from importlib import resources as _pkg_resources


# =============== Manage the project cache folder ================
# Resolve the user cache / config directory from env var, or default to ~/.tiptorch
_cache_env = os.environ.get("TIPTORCH_CACHE")
if _cache_env:
    CACHE_PATH = Path(_cache_env).expanduser().resolve()
else:
    CACHE_PATH = Path("~/.tiptorch").expanduser().resolve()

# Create the project directory if it doesn't exist
if not CACHE_PATH.exists():
    warnings.warn(
        f"TipTorch cache folder not found. Creating a new one at: {CACHE_PATH}. "
        "If you want to specify another folder, please create a TIPTORCH_CACHE "
        "environment variable pointing to your desired location."
    )
    CACHE_PATH.mkdir(parents=True, exist_ok=True)


# Generate a default project config if not found — copy from bundled read-only template
path_to_config = CACHE_PATH / "project_config.json"

if not path_to_config.exists():
    _res_dir = Path(__file__).parent / "_resources"
    _default_config_src = _res_dir / "project_config_default.json"
    shutil.copy2(str(_default_config_src), str(path_to_config))
    warnings.warn(f"Config with default settings created at: {path_to_config}.")


# Load project-wide folders settings
with open(path_to_config, "r") as f:
    project_settings = json.load(f)


def update_config(updates: dict) -> None:
    """
    Merge *updates* into the on-disk project config and reload ``project_settings``.

    Only the keys present in *updates* are changed; all other keys are preserved.
    Raises ``KeyError`` if any key in *updates* is not already in the config.
    """
    with open(path_to_config, "r") as f:
        config = json.load(f)

    unknown = set(updates) - set(config)
    if unknown:
        raise KeyError(f"Unknown config key(s): {unknown}. Valid keys: {set(config)}")

    config.update(updates)

    # Only write if something actually changed — avoids race conditions when
    # multiple subprocesses import this module concurrently.
    if config != json.loads(path_to_config.read_text("utf-8")):
        with open(path_to_config, "w") as f:
            json.dump(config, f, indent=4)

    project_settings.update(config)


# =========================== Project-wide settings and paths ===========================
# Make sure paths are absolute when they're relative
def _resolve_path(raw: str, base: Path) -> Path:
    p = Path(raw)
    return (base / p).resolve() if not p.is_absolute() else p.resolve()

# Model weights folder
WEIGHTS_FOLDER  = _resolve_path(project_settings["model_weights"], CACHE_PATH)
# Where data is stored
DATA_FOLDER     = _resolve_path(project_settings["data"],  CACHE_PATH)
# Folder where all reduced telemetry necessary for model calibration is stored
TELEMETRY_CACHE = _resolve_path(project_settings["reduced_telemetry"], CACHE_PATH)
# Folder to store instrument-specific calibrations
CALIBRATIONS_PATH = _resolve_path(project_settings["calibrations"], CACHE_PATH)
# Folder where parameter files for different science instruments are stored
PARAMETER_FILES_PATH = _resolve_path(project_settings["parameter_files"], CACHE_PATH)
# Folder where resource packs are stored
RESOURCE_PACKS_DIR = _resolve_path(project_settings["resource_packs"], CACHE_PATH)

TEMP_DIR = _resolve_path(project_settings["temp_folder"], CACHE_PATH)

# GDrive URL or file ID for the remote registry.json
REGISTRY_URL = project_settings.get("registry_url", "")

# =============== Device and default floating-point type settings ================
# Default floating-point data type used across the project
default_torch_type = torch.float32

def resolve_device(preferred: str) -> torch.device:
    global default_torch_type
    preferred = preferred.lower()
    # TODO: implement MPS support; for now fall through to CPU
    if platform.system() == "Darwin" and getattr(torch.backends, "mps", None) is not None and getattr(torch.backends.mps, "is_available", lambda: False)():
        torch.set_default_dtype(torch.float32)
        default_torch_type = torch.float32
        warnings.warn("MPS (Apple Silicon GPU) support is not yet implemented. Using CPU.")
        return torch.device("cpu")

    if "cuda" in preferred:
        if torch.cuda.is_available():
            index = torch.device(preferred).index or 0
            if index >= torch.cuda.device_count():
                warnings.warn(f"Preferred CUDA device index {index} is out of range (only {torch.cuda.device_count()} available). Falling back to 'cuda:0'.")
                return torch.device('cuda:0')
            else:
                return torch.device(preferred)
        else:
            warnings.warn("CUDA is not available. Falling back to CPU.")
            return torch.device("cpu")
    
    return torch.device("cpu")


default_device = resolve_device(project_settings["device"])
project_settings["device"] = str(default_device) # overwrite with resolved device string for consistency

# =============== GPU/Backend detection and setup ================
# Check if GPU is available and has sufficient VRAM to use CuPy
try:
    import cupy as xp
    device_info = xp.cuda.runtime.getDeviceProperties(0)
    total_memory = device_info["totalGlobalMem"] / (1024**3)
    available_memory = total_memory

    use_cupy = available_memory > 2.0

    if not use_cupy:
        warnings.warn(
            f"GPU detected but only {available_memory:.2f}GB VRAM available "
            "(< 2GB required). Using CPU backend instead."
        )
        xp = np

except ImportError:
    # CuPy is optional (conda setup, or the cupy-cuda12 / cupy-cuda13 extras): only a log message, not a warning at every import
    xp = np
    use_cupy = False
    logging.getLogger(__name__).info("CuPy is not installed: data pre-processing uses NumPy on the CPU. PyTorch is not affected and runs "
                                     "on default_device.")

except Exception as e:
    xp = np
    use_cupy = False
    warnings.warn(f"Error during CuPy/GPU detection or initialization:\n {str(e)}. Using NumPy instead.")

# The resolved device is kept in memory only. It must not be written back to project_config.json: the resolution depends on
# the process environment (CUDA_VISIBLE_DEVICES, a CPU-only run), and persisting it silently replaced the user's preference
# (e.g. 'cuda:1') by 'cpu' or 'cuda:0' for every later run.


# =============== Lazy resource synchronization ================
_resources_synced = False


def ensure_resources() -> None:
    """
    Installs the resource packs (instrument files, calibrators) and keeps them up to date with the remote registry, checked at most once a
    day (sync_resource_packs). With "update_resources": false in project_config.json, only the missing packs are installed and the
    installed ones are never replaced, e.g. on a machine where the packs are produced.

    Called automatically when ``_config`` is imported.
    """
    global _resources_synced
    if _resources_synced:
        return
    _resources_synced = True

    from tiptorch.managers.resources_manager import fetch_all_resource_packs, sync_resource_packs
    if project_settings.get("update_resources", True):
        sync_resource_packs()
    else:
        fetch_all_resource_packs()


# Trigger resource synchronization on import
ensure_resources()


# %%
