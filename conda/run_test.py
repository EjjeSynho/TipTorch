# Run by conda-build after it installs the package in the test environment (see meta.yaml).
# Importing tiptorch._config creates the cache folder and downloads the resource packs: use a temporary folder, not ~/.tiptorch.
import importlib
import os
import tempfile

os.environ["TIPTORCH_CACHE"] = tempfile.mkdtemp(prefix="tiptorch_test_cache_")

for module in [
    "tiptorch",
    "tiptorch._config",
    "tiptorch.PSF_models.TipTorch",
    "tiptorch.PSF_models.IRDIS_wrapper",
    "tiptorch.PSF_models.NFM_wrapper",
    "tiptorch.managers.config_manager",
    "tiptorch.managers.input_manager",
    "tiptorch.tools.utils",
    "tiptorch.tools.normalizers",
    "tiptorch.tools.cubic_splines",
]:
    importlib.import_module(module)
    print("imported", module)
