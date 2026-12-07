#!/usr/bin/env bash
set -euo pipefail

# ─── Configuration ──────────────────────────────────────────────────────────
USE_MAMBA=true
ENV_NAME="TipTorch"
PYTHON_VERSION="3.12"
DEVELOPMENT=false

# AMD AOCL mode (AMD CPUs on Linux). Benchmark on a Zen 5 Threadripper (2026-12): AMD's AOCL 5.2 build of SciPy was up to 1.4x
# (1 thread) and 1.8x (8 threads) faster than OpenBLAS on dense LAPACK (solve, Cholesky, eigh) and equal on matrix products, while
# conda-forge's BLIS and MKL were 1.5-6x slower than OpenBLAS. conda-forge's own AOCL libraries cannot serve NumPy (no
# cblas_zdotc_sub), so AOCL comes only from AMD's wheels, downloaded by hand (browser + EULA): the script never downloads them.
#   auto       = AMD's AOCL wheels if they are in AMD_WHEEL_CACHE, conda-forge's OpenBLAS otherwise (default)
#   amd-wheels = AMD's AOCL wheels; stop if they are missing
#   off        = conda-forge's OpenBLAS
AMD_AOCL_MODE="auto"        # auto|off|amd-wheels
AMD_WHEEL_CACHE="${PWD}/amd_aocl_wheels"

# Versions of AMD's AOCL 6.0 wheels (2026-11, Python 3.11-3.13, gcc builds); conda installs the same NumPy/SciPy versions, whose
# files the wheels replace. NumPy and SciPy must come from the same AOCL release: each AMD SciPy caps the NumPy it supports.
AMD_NUMPY_VERSION="2.4.3"
AMD_SCIPY_VERSION="1.17.0"
AMD_NUMEXPR_VERSION="2.13.1"
AMD_AOCL_SPARSE_VERSION="0.1.0"

function usage() {
  echo "Usage: $0 [--no-mamba] [--env-name NAME] [--python-version VERSION] [--development]"
  echo "          [--amd-aocl auto|off|amd-wheels] [--amd-wheel-cache DIR]"
  echo "          [-h|--help]"
  echo
  echo "Options:"
  echo "  --no-mamba             Skip installing and using mamba; force use of conda"
  echo "  --env-name NAME        Set environment name (default: TipTorch)"
  echo "  --python-version VER   Set Python version (default: 3.12)"
  echo "  --development          Include development packages (Jupyter, etc.)"
  echo
  echo "AMD options (AMD CPUs on Linux):"
  echo "  --amd-aocl MODE        auto: AMD's AOCL NumPy/SciPy wheels if they are in the wheel cache, OpenBLAS otherwise (default)"
  echo "                         amd-wheels: AMD's AOCL wheels, stop if they are missing"
  echo "                         off: OpenBLAS"
  echo "  --amd-wheel-cache DIR  Directory with the AMD AOCL wheels, downloaded by hand (default: ./amd_aocl_wheels)"
  echo
  echo "AMD's AOCL wheels are faster than OpenBLAS on dense linear algebra. For Python 3.12, download the AOCL 6.0 gcc builds from AMD"
  echo "(https://www.amd.com/en/developer/zen-software-studio/applications/python-libraries-with-aocl.html):"
  echo "  numpy-${AMD_NUMPY_VERSION}-cp312-cp312-linux_x86_64.whl"
  echo "  scipy-${AMD_SCIPY_VERSION}-cp312-cp312-linux_x86_64.whl"
  echo "Optional:"
  echo "  numexpr-${AMD_NUMEXPR_VERSION}-cp312-cp312-linux_x86_64.whl"
  echo "  aocl_sparse-${AMD_AOCL_SPARSE_VERSION}-cp312-cp312-linux_x86_64.whl"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-mamba)
      USE_MAMBA=false
      shift
      ;;
    --env-name)
      ENV_NAME="$2"
      shift 2
      ;;
    --python-version)
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --development)
      DEVELOPMENT=true
      shift
      ;;
    --amd-aocl)
      AMD_AOCL_MODE="$2"
      shift 2
      ;;
    --amd-wheel-cache)
      AMD_WHEEL_CACHE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Unknown option: $1"
      usage
      ;;
  esac
done

case "$AMD_AOCL_MODE" in
  auto|off|amd-wheels) ;;
  conda)
    echo "❌ --amd-aocl conda was removed: NumPy/SciPy never used conda-forge's AOCL libraries (they stay on OpenBLAS)."
    echo "   Valid modes: auto, off, amd-wheels"
    exit 1
    ;;
  *)
    echo "❌ Invalid --amd-aocl mode: $AMD_AOCL_MODE"
    echo "   Valid modes: auto, off, amd-wheels"
    exit 1
    ;;
esac

# ─── Abort on Windows ───────────────────────────────────────────────────────
UNAME="$(uname | tr '[:upper:]' '[:lower:]')"
if [[ "$UNAME" == msys* || "$UNAME" == mingw* || "$UNAME" == cygwin* ]]; then
  echo "⚠️  This setup script does not support Windows. Please use the PowerShell installer instead."
  exit 1
fi

# ─── Install mamba if not present ───────────────────────────────────────────
if ! command -v mamba &>/dev/null; then
  if [[ "$USE_MAMBA" == "true" ]]; then
    echo "→ mamba not found. Installing into base for faster solving…"
    conda install -n base mamba -c conda-forge -y || {
      echo "⚠️  Failed to install mamba. Continuing with conda."
    }
  else
    echo "→ mamba not found, but installation skipped per user request."
  fi
else
  echo "→ mamba is already installed."
fi

# ─── Pick solver ────────────────────────────────────────────────────────────
if [[ "$USE_MAMBA" == "true" && $(command -v mamba &>/dev/null; echo $?) -eq 0 ]]; then
  SOLVER="mamba"
else
  SOLVER="conda"
fi

echo "→ Using solver: $SOLVER"

# ─── Detect platform / CPU vendor ───────────────────────────────────────────
if [[ "$UNAME" == linux* ]]; then
  PLATFORM="linux"
elif [[ "$UNAME" == darwin* ]]; then
  PLATFORM="osx"
else
  PLATFORM="linux"
fi

INTEL_CPU=false
AMD_CPU=false

if [[ -f /proc/cpuinfo ]]; then
  if grep -q "vendor_id.*GenuineIntel" /proc/cpuinfo; then
    INTEL_CPU=true
  fi
  if grep -q "vendor_id.*AuthenticAMD" /proc/cpuinfo; then
    AMD_CPU=true
  fi
elif [[ "$PLATFORM" == "osx" ]]; then
  CPU_BRAND=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "")
  if [[ "$CPU_BRAND" == *"Intel"* ]]; then
    INTEL_CPU=true
  fi
  if [[ "$CPU_BRAND" == *"AMD"* || "$CPU_BRAND" == *"Ryzen"* || "$CPU_BRAND" == *"EPYC"* ]]; then
    AMD_CPU=true
  fi
fi

AMD_AOCL_ELIGIBLE=false
if [[ "$AMD_CPU" == "true" && "$PLATFORM" == "linux" ]]; then
  AMD_AOCL_ELIGIBLE=true
fi

# ─── AMD AOCL wheels: decided before anything is installed ──────────────────
PY_TAG="cp${PYTHON_VERSION/./}"
USE_AMD_WHEELS=false

function amd_eula_page_for_package() {
  local base="https://www.amd.com/en/developer/zen-software-studio/applications/python-libraries-with-aocl"
  case "$1" in
    numpy)       echo "$base/numpy/eula/numpy-6-0-eula-gcc.html" ;;
    scipy)       echo "$base/scipy/eula/scipy-6-0-eula-gcc.html" ;;
    numexpr)     echo "$base/numexpr/eula/numexpr-6-0-eula-gcc.html" ;;
    aocl_sparse) echo "$base/scipy/eula/scipy-sparse-extension-6-0-eula.html" ;;
  esac
}

function amd_wheel_filename() {
  case "$1" in
    numpy)       echo "numpy-${AMD_NUMPY_VERSION}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl" ;;
    scipy)       echo "scipy-${AMD_SCIPY_VERSION}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl" ;;
    numexpr)     echo "numexpr-${AMD_NUMEXPR_VERSION}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl" ;;
    aocl_sparse) echo "aocl_sparse-${AMD_AOCL_SPARSE_VERSION}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl" ;;
  esac
}

function amd_wheel_path() {
  echo "$AMD_WHEEL_CACHE/$(amd_wheel_filename "$1")"
}

function amd_required_wheels_present() {
  [[ -f "$(amd_wheel_path numpy)" && -f "$(amd_wheel_path scipy)" ]]
}

function print_amd_wheel_downloads() {
  echo "   Download them in a browser (AMD's EULA) into $AMD_WHEEL_CACHE:"
  local package
  for package in numpy scipy numexpr aocl_sparse; do
    if [[ ! -f "$(amd_wheel_path "$package")" ]]; then
      local optional=""
      [[ "$package" == "numexpr" || "$package" == "aocl_sparse" ]] && optional=" (optional)"
      echo "     $(amd_wheel_filename "$package")${optional}: $(amd_eula_page_for_package "$package")?filename=$(amd_wheel_filename "$package")"
    fi
  done
}

function configure_amd_aocl_mode() {
  USE_AMD_WHEELS=false
  [[ "$AMD_AOCL_MODE" == "off" ]] && return

  if [[ "$AMD_AOCL_ELIGIBLE" != "true" ]]; then
    if [[ "$AMD_AOCL_MODE" == "amd-wheels" ]]; then
      echo "❌ --amd-aocl amd-wheels needs an AMD CPU on Linux."
      exit 1
    fi
    return
  fi

  case "$PYTHON_VERSION" in
    3.11|3.12|3.13) ;;
    *)
      if [[ "$AMD_AOCL_MODE" == "amd-wheels" ]]; then
        echo "❌ AMD's AOCL wheels exist for Python 3.11, 3.12 and 3.13, not $PYTHON_VERSION."
        exit 1
      fi
      echo "→ AMD CPU, but AMD's AOCL wheels do not exist for Python $PYTHON_VERSION: using OpenBLAS."
      return
      ;;
  esac

  if amd_required_wheels_present; then
    USE_AMD_WHEELS=true
    echo "→ AMD CPU: using AMD's AOCL NumPy/SciPy wheels from $AMD_WHEEL_CACHE"
  elif [[ "$AMD_AOCL_MODE" == "amd-wheels" ]]; then
    echo "❌ AMD's AOCL NumPy/SciPy wheels are missing."
    print_amd_wheel_downloads
    exit 1
  else
    echo "→ AMD CPU: AMD's AOCL NumPy/SciPy wheels are not in $AMD_WHEEL_CACHE, using OpenBLAS."
    echo "   The AOCL wheels are faster on dense linear algebra (solve, Cholesky, eigh); to use them, rerun after the download."
    print_amd_wheel_downloads
  fi
}

configure_amd_aocl_mode

# ─── NVIDIA GPU detection ───────────────────────────────────────────────────
# A GPU needs a working driver: `nvidia-smi -L` lists the GPUs. The CUDA version is the highest one the driver supports (the header
# of `nvidia-smi`); the PyTorch build is chosen from it by uv (--torch-backend=auto), see below. The CUDA toolkit (nvcc) is not needed.
CUDA_AVAILABLE=false
CUDA_VERSION="none"

if command -v nvidia-smi &>/dev/null && nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then
  CUDA_AVAILABLE=true
  CUDA_VERSION=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -n1)
  CUDA_VERSION=${CUDA_VERSION:-unknown}
  echo "→ NVIDIA GPU detected, the driver supports CUDA $CUDA_VERSION"
else
  echo "→ No NVIDIA GPU detected (nvidia-smi missing or lists no GPU)"
fi

echo "→ Configuration:"
echo "   ENV_NAME=$ENV_NAME"
echo "   PYTHON_VERSION=$PYTHON_VERSION"
echo "   DEVELOPMENT=$DEVELOPMENT"
echo "   USE_MAMBA=$USE_MAMBA"
echo "   AMD_AOCL_MODE=$AMD_AOCL_MODE"
echo "   AMD_WHEEL_CACHE=$AMD_WHEEL_CACHE"
echo "   PLATFORM=$PLATFORM"
echo "   INTEL_CPU=$INTEL_CPU"
echo "   AMD_CPU=$AMD_CPU"
echo "   AMD_AOCL_ELIGIBLE=$AMD_AOCL_ELIGIBLE"
echo "   USE_AMD_WHEELS=$USE_AMD_WHEELS"
echo "   CUDA_AVAILABLE=$CUDA_AVAILABLE"
echo "   CUDA_VERSION=$CUDA_VERSION"

# ─── Build environment.yml ──────────────────────────────────────────────────
ENV_YML="environment.yml"
cat > "$ENV_YML" <<EOF
name: $ENV_NAME
channels:
  - nodefaults
EOF

if [[ "$INTEL_CPU" == "true" && "$USE_AMD_WHEELS" != "true" ]]; then
  cat >> "$ENV_YML" <<EOF
  - https://software.repos.intel.com/python/conda
EOF
  echo "→ Intel CPU detected, adding Intel Python channel with priority"
fi

cat >> "$ENV_YML" <<EOF
  - conda-forge

dependencies:
  - python=$PYTHON_VERSION
EOF

# Numerical stack. With AMD's wheels, conda installs the same NumPy/SciPy versions (so that every conda package is solved against
# them), and pip then replaces their files with AMD's AOCL builds.
if [[ "$USE_AMD_WHEELS" == "true" ]]; then
  cat >> "$ENV_YML" <<EOF
  - numpy=$AMD_NUMPY_VERSION
  - scipy=$AMD_SCIPY_VERSION
  - scikit-learn
EOF
else
  cat >> "$ENV_YML" <<EOF
  - numpy>=2.0
  - scipy
  - scikit-learn
EOF
fi

# Intel MKL packages for Intel systems only, and only when not using AMD mode.
if [[ "$INTEL_CPU" == "true" && "$USE_AMD_WHEELS" != "true" ]]; then
  cat >> "$ENV_YML" <<EOF
  - mkl
  - mkl-service
  - mkl_fft
  - mkl_random
EOF
  echo "→ Adding explicit Intel MKL packages"
fi

# Common packages
cat >> "$ENV_YML" <<EOF
  - pandas
  - matplotlib
  - seaborn
  - plotly
  - scikit-image
  - tabulate
  - tqdm
  - gdown
  - pooch
  - astropy>=7.0
  - astroquery
  - photutils>=2.0
  - imageio
  - gwcs
  - asdf
  - asdf-astropy
  - mpl-scatter-density
  - ipykernel
  - jupyterlab
EOF

# torchmetrics and pytorch-model-summary are installed with pip after PyTorch: their conda-forge builds depend on conda's own PyTorch
if [[ "$DEVELOPMENT" == "true" ]]; then
  cat >> "$ENV_YML" <<EOF
  - imbalanced-learn
  - shap
  - networkx
  - statsmodels
  - invoke
  - nbconvert
EOF
  echo "→ Development packages will be included"
else
  echo "→ Skipping development packages. Use --development flag to include them."
fi

cat >> "$ENV_YML" <<EOF
  - pip
  - pip:
    - pillow
    - xgboost
EOF

if [[ "$DEVELOPMENT" == "true" ]]; then
  cat >> "$ENV_YML" <<EOF
    - elasticsearch==6.8.2
    - elasticsearch-dsl==6.4.0
EOF
fi

echo "→ Generated $ENV_YML"

# ─── Create environment ─────────────────────────────────────────────────────
echo
echo "▶ Creating environment '$ENV_NAME' with $SOLVER…"
$SOLVER env create -f "$ENV_YML" -v
echo "✅ Environment '$ENV_NAME' created."

# ─── The environment's own Python, by full path ─────────────────────────────
# From here on, python, pip and uv are called by the environment's full path, never through `conda run` + PATH: a PATH that already
# starts with another environment's bin (a VS Code terminal with a selected interpreter, for instance) would send them there.
ENV_PREFIX=$(conda run -n "$ENV_NAME" printenv CONDA_PREFIX | sed '/^[[:space:]]*$/d' | tail -n 1)    # conda run adds a blank line
PY="$ENV_PREFIX/bin/python"
if [[ -z "$ENV_PREFIX" || ! -x "$PY" ]]; then
  echo "❌ Could not find the Python of environment '$ENV_NAME' (prefix: '${ENV_PREFIX}')."
  exit 1
fi
export PATH="$ENV_PREFIX/bin:$PATH"
echo "→ Environment prefix: $ENV_PREFIX"

# ─── Fix runtime library lookup inside the Conda environment ────────────────
echo
echo "→ Adding Conda activation hook to prioritize environment libraries…"

mkdir -p "$ENV_PREFIX/etc/conda/activate.d"
cat > "$ENV_PREFIX/etc/conda/activate.d/fix_libstdcxx.sh" <<'EOF'
#!/usr/bin/env bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
EOF
chmod +x "$ENV_PREFIX/etc/conda/activate.d/fix_libstdcxx.sh"

# Also apply it to the current installer process: the commands below run the environment's Python directly, without activation hooks.
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:${LD_LIBRARY_PATH:-}"

echo "✅ Added activation hook:"
echo "   $ENV_PREFIX/etc/conda/activate.d/fix_libstdcxx.sh"

# ─── AMD's AOCL wheels: install, then keep them ─────────────────────────────
if [[ "$USE_AMD_WHEELS" == "true" ]]; then
  echo
  AMD_PIP_PINS=()
  for package in numpy scipy numexpr aocl_sparse; do
    wheel="$(amd_wheel_path "$package")"
    [[ -f "$wheel" ]] || continue    # numpy and scipy were checked before; numexpr and aocl_sparse are optional
    echo "→ Installing AMD's AOCL wheel $(basename "$wheel")"
    "$PY" -m pip install --force-reinstall --no-deps "$wheel"
    version="$(basename "$wheel" | cut -d- -f2)"
    AMD_PIP_PINS+=("$package==$version")
  done

  # Without pins, a later 'pip install' or 'conda update' that wants another NumPy/SciPy silently replaces AMD's builds with standard
  # ones. conda-meta/pinned holds conda; PIP_CONSTRAINT / UV_CONSTRAINT (environment variables of the environment) hold pip and uv,
  # which then fail with a version conflict instead. To lift the pins: conda env config vars unset -n ENV PIP_CONSTRAINT UV_CONSTRAINT
  # and remove the numpy/scipy lines from conda-meta/pinned.
  AMD_CONSTRAINTS="$ENV_PREFIX/etc/amd_aocl_constraints.txt"
  printf '%s\n' "${AMD_PIP_PINS[@]}" > "$AMD_CONSTRAINTS"
  printf '%s\n' "numpy ==$AMD_NUMPY_VERSION" "scipy ==$AMD_SCIPY_VERSION" >> "$ENV_PREFIX/conda-meta/pinned"
  conda env config vars set -n "$ENV_NAME" PIP_CONSTRAINT="$AMD_CONSTRAINTS" UV_CONSTRAINT="$AMD_CONSTRAINTS" >/dev/null
  export PIP_CONSTRAINT="$AMD_CONSTRAINTS" UV_CONSTRAINT="$AMD_CONSTRAINTS"    # for the installs below
  echo "✅ AMD's AOCL wheels installed and pinned ($AMD_CONSTRAINTS, $ENV_PREFIX/conda-meta/pinned)"
fi

# ─── Install PyTorch ────────────────────────────────────────────────────────
# uv picks the PyTorch build that matches the driver: the newest CUDA index the driver supports on NVIDIA machines, the CPU build
# otherwise. A fixed index ages (the cu128 index stopped at PyTorch 2.11). torchaudio is not installed: TipTorch does not use it, and
# its last release would hold PyTorch back.
echo
echo "→ Installing PyTorch, with the build that uv picks for this machine…"
"$PY" -m pip install uv
"$PY" -m uv pip install --python "$PY" torch torchvision --torch-backend=auto

if [[ "$CUDA_AVAILABLE" == "true" ]]; then
  echo "→ Verifying PyTorch CUDA installation…"
  CUDA_CHECK=$("$PY" -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'Device count: {torch.cuda.device_count()}')" 2>&1 || true)
  if echo "$CUDA_CHECK" | grep -q "CUDA available: True"; then
    echo "✅ PyTorch CUDA verification successful."
    echo "$CUDA_CHECK"
  else
    echo "❌ PyTorch was installed, but CUDA is not available. Output:"
    echo "$CUDA_CHECK"
    echo "   Refusing to silently continue with CPU PyTorch on a CUDA machine."
    exit 1
  fi
fi

echo "✅ PyTorch installation step complete."

# Development packages that need PyTorch: from PyPI, on top of the PyTorch above (their conda-forge builds bring conda's own PyTorch)
if [[ "$DEVELOPMENT" == "true" ]]; then
  echo "→ Installing torchmetrics and pytorch-model-summary…"
  "$PY" -m pip install torchmetrics pytorch-model-summary
fi

# ─── Install CUDA Python bindings and CuPy for CUDA systems ─────────────────
echo
if [[ "$CUDA_AVAILABLE" == "true" ]]; then
  # cuda-python and the CuPy wheel must match the CUDA major version of PyTorch: PyTorch requires cuda-bindings of its own CUDA
  # major (cu12x: <13), and CuPy uses PyTorch's CUDA libraries (nvrtc, cuBLAS, cuFFT)
  TORCH_CUDA_MAJOR=$("$PY" -c "import torch; print(torch.version.cuda.split('.')[0])" | tr -d '[:space:]')
  echo "→ Installing CUDA Python bindings for CUDA ${TORCH_CUDA_MAJOR}.x…"
  "$PY" -m pip install "cuda-python==${TORCH_CUDA_MAJOR}.*"

  echo "→ Installing CuPy for CUDA ${TORCH_CUDA_MAJOR}.x…"
  "$PY" -m pip install "cupy-cuda${TORCH_CUDA_MAJOR}x" || {
    echo "⚠️  Failed to install CuPy, but continuing…"
  }
else
  echo "→ CUDA not available, skipping CuPy installation"
fi

# ─── Install pytorch-minimize ───────────────────────────────────────────────
echo
echo "→ Attempting to install 'pytorch-minimize' from PyPI…"
if "$PY" -m pip install pytorch-minimize; then
  echo "✅ Successfully installed 'pytorch-minimize' from PyPI."
else
  echo "⚠️  'pytorch-minimize' not found on PyPI or installation failed. Falling back to GitHub…"

  if [[ ! -d "../pytorch-minimize" ]]; then
    echo "→ Cloning pytorch-minimize to ../pytorch-minimize…"
    git clone https://github.com/rfeinman/pytorch-minimize.git ../pytorch-minimize
  else
    echo "→ Found existing pytorch-minimize at ../pytorch-minimize"
  fi

  echo "→ Installing 'pytorch-minimize' from local Git repository…"
  "$PY" -m pip install -e ../pytorch-minimize
fi

# ─── Install tiptorch package in editable mode ──────────────────────────────
echo
echo "→ Installing tiptorch package in editable mode…"
"$PY" -m pip install -e .

# ─── Verification ───────────────────────────────────────────────────────────
echo
echo "→ Verifying numerical libraries…"
"$PY" - <<'PY'
import sys
print("Python:", sys.version)

try:
    import numpy as np
    print("NumPy:", np.__version__)
    try:
        np.show_config()
    except Exception as exc:
        print("NumPy show_config failed:", exc)
except Exception as exc:
    print("NumPy import failed:", exc)

try:
    import scipy
    print("SciPy:", scipy.__version__)
except Exception as exc:
    print("SciPy import failed:", exc)

try:
    import numexpr
    print("NumExpr:", numexpr.__version__)
except Exception as exc:
    print("NumExpr import failed:", exc)

try:
    import sklearn
    print("scikit-learn:", sklearn.__version__)
except Exception as exc:
    print("scikit-learn import failed:", exc)

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("Torch CUDA available:", torch.cuda.is_available())
    print("Torch CUDA version:", torch.version.cuda)
    print("Torch CUDA device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("Torch CUDA device 0:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("PyTorch import failed:", exc)
PY

echo
echo "🎉 Environment setup complete!"
echo "   To start using it, run: conda activate $ENV_NAME"
