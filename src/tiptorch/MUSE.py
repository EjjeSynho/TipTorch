"""
MUSE Narrow-Field Mode observations:

    from tiptorch.MUSE import MUSEObservation

MUSEObservation and the modules it uses (tools/, data_processing/, machine_learning/ and fitting/ of the TipTorch repository) are not
part of the tiptorch package yet. This module makes them importable from an installation made with ``pip install -e .`` in a clone of
the repository (see README.md), from any folder, so that code using them does not need to set up the import path itself. The import
above stays valid when they move into the package.
"""
import sys
from pathlib import Path

# src/tiptorch/MUSE.py -> the repository folder (the installation is editable: the package is the one of the repository)
_REPO_ROOT = Path(__file__).resolve().parents[2]

if not (_REPO_ROOT / "tools" / "observations.py").is_file():
    raise ImportError(
        "tiptorch.MUSE needs the TipTorch repository: install TipTorch from a clone of it with `pip install -e .` (see README.md). "
        f"Not found: {_REPO_ROOT / 'tools' / 'observations.py'}"
    )

# First on the path, so that the repository's tools/ is the one imported. Its other folders are namespace packages (no __init__.py),
# which never take precedence over an installed package of the same name.
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.observations import MUSEObservation, PSFCube  # noqa: E402

__all__ = ["MUSEObservation", "PSFCube"]
