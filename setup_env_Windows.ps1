<#
.SYNOPSIS
  Create the Conda environment for running TipTorch on Windows with optional CUDA support.

.DESCRIPTION
  • Installs mamba in base if requested (for faster, low-memory solves).  
  • Detects Intel CPU → adds Intel Python conda channel with priority.  
  • Detects NVIDIA GPU via nvidia-smi → if present, installs PyTorch with CUDA support.  
  • Generates an environment.yml with:
      - nodefaults, conda-forge channels (+ Intel channel on Intel CPUs)  
      - python + NumPy/SciPy/Sklearn + Intel MKL on Intel systems  
      - common libs + pip requirements (pytorch-minimize, photutils, etc.)  
  • Invokes mamba (or conda) to build the env verbosely.
  • Installs PyTorch with uv, which picks the build matching the GPU driver (the CPU build without an NVIDIA GPU).
  • Installs CuPy (matching PyTorch's CUDA version) and cuda-python on CUDA systems.
  • Attempts to install pytorch-minimize from PyPI first; if that fails, falls back to GitHub.
  • Installs tiptorch in editable mode.
  
.PARAMETER InstallMamba
  If specified, attempts to install mamba into the base environment if it's not already present.  
  If not specified, skips any automatic mamba installation and uses conda if mamba is missing.
#>

# ─── 0) Configuration ───────────────────────────────────────────────────────
param (
    [switch]$InstallMamba,
    [string]$EnvName = 'TipTorch',
    [string]$PythonVersion = '3.12',
    [switch]$Development
)
# EXAMPLE USAGE: .\setup_env_Windows.ps1 -InstallMamba -EnvName "TipTorch" -PythonVersion "3.12" -Development

# ─── 1) Ensure Windows PowerShell ───────────────────────────────────────────
if ($env:OS -ne 'Windows_NT') {
    Write-Host "⚠️  This script only supports Windows PowerShell." -ForegroundColor Yellow
    exit 1
}

# ─── 2) Install mamba if not present (recommended for speed) ──────────────────
if (-not (Get-Command mamba -ErrorAction SilentlyContinue)) {
    if ($InstallMamba) {
        Write-Host "→ mamba not found. Installing into base for faster solving…" -ForegroundColor Cyan
        conda install -n base mamba -c conda-forge -y
        if ($LASTEXITCODE -eq 0) {
            Write-Host "→ mamba installed successfully." -ForegroundColor Green
        } else {
            Write-Host "⚠️  Failed to install mamba. Continuing with conda." -ForegroundColor Yellow
        }
    } else {
        Write-Host "→ mamba not found: using conda (pass -InstallMamba to install mamba into the base environment)." -ForegroundColor Yellow
    }
} else {
    Write-Host "→ mamba is already installed." -ForegroundColor Green
}

# ─── 3) Pick solver ─────────────────────────────────────────────────────────
$Solver = if (Get-Command mamba -ErrorAction SilentlyContinue) { 'mamba' } else { 'conda' }
Write-Host "→ Using solver: $Solver" -ForegroundColor Cyan

# ─── 4) Detect CPU vendor & CUDA ────────────────────────────────────────────
$CpuVendor = (Get-CimInstance Win32_Processor).Manufacturer
$IntelCPU  = $CpuVendor -match 'Intel'

# NVIDIA GPU detection: a GPU needs a working driver, and `nvidia-smi -L` lists the GPUs. The CUDA version in the header of `nvidia-smi`
# is the highest one the driver supports; uv picks the PyTorch build from the driver (step 7). The CUDA toolkit (nvcc) is not needed.
$CudaPresent = $false
$CudaVersion = "none"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $GpuList = & nvidia-smi -L 2>$null
    if ($LASTEXITCODE -eq 0 -and ($GpuList -match '^GPU ')) {
        $CudaPresent = $true
        $SmiHeader = (& nvidia-smi 2>$null) -join "`n"
        $CudaVersion = if ($SmiHeader -match 'CUDA Version:\s*([0-9.]+)') { $Matches[1] } else { 'unknown' }
        Write-Host "→ NVIDIA GPU detected, the driver supports CUDA $CudaVersion" -ForegroundColor Green
    }
}
if (-not $CudaPresent) {
    Write-Host "→ No NVIDIA GPU detected (nvidia-smi missing or lists no GPU)" -ForegroundColor Yellow
}

Write-Host "→ Detected: PLATFORM=windows, INTEL_CPU=$IntelCPU, CUDA_AVAILABLE=$CudaPresent" -ForegroundColor Cyan

# ─── 5) Build environment.yml ──────────────────────────────────────────────
$Yml = @()
$Yml += "name: $EnvName"
$Yml += 'channels:'
$Yml += '  - nodefaults'

# Add Intel channel first (higher priority) if Intel CPU is detected
if ($IntelCPU) {
    $Yml += '  - https://software.repos.intel.com/python/conda'
    Write-Host "→ Intel CPU detected, adding Intel Python channel with priority" -ForegroundColor Green
}

$Yml += '  - conda-forge'

if (-not $IntelCPU) {
    Write-Host "→ Non-Intel CPU detected, skipping Intel channel" -ForegroundColor Yellow
}
$Yml += ''
$Yml += 'dependencies:'
$Yml += "  - python=$PythonVersion"

# Core scientific packages with Intel MKL support if Intel CPU detected
$Yml += '  - numpy>=2.0'
$Yml += '  - scipy'
$Yml += '  - scikit-learn'

# Add Intel MKL packages explicitly for Intel systems to avoid pip conflicts
if ($IntelCPU) {
    $Yml += '  - mkl'
    $Yml += '  - mkl-service'
    $Yml += '  - mkl_fft'
    $Yml += '  - mkl_random'
    Write-Host "→ Adding explicit Intel MKL packages to prevent pip conflicts" -ForegroundColor Green
}

# Common Conda packages
$Yml += '  - pandas'
$Yml += '  - matplotlib'
$Yml += '  - seaborn'
$Yml += '  - plotly'
$Yml += '  - scikit-image'
$Yml += '  - tabulate'
$Yml += '  - tqdm'
$Yml += '  - gdown'
$Yml += '  - pooch'
$Yml += '  - astropy>=7.0'
$Yml += '  - astroquery'
$Yml += '  - photutils>=2.0'
$Yml += '  - imageio'
$Yml += '  - gwcs'
$Yml += '  - asdf'
$Yml += '  - asdf-astropy'
$Yml += '  - mpl-scatter-density'
$Yml += '  - ipykernel'
$Yml += '  - jupyterlab'

# Development packages (only if Development flag is set). torchmetrics and pytorch-model-summary are installed with pip after
# PyTorch (step 7): their conda-forge builds depend on conda's own PyTorch.
if ($Development) {
    $Yml += '  - imbalanced-learn'
    $Yml += '  - shap'
    $Yml += '  - networkx'
    $Yml += '  - statsmodels'
    $Yml += '  - invoke'
    $Yml += '  - nbconvert'
} else {
    Write-Host "→ Skipping development packages. Use -Development flag to include them." -ForegroundColor Yellow
}

$Yml += '  - pip'

# PyTorch will be installed via pip after environment creation

# Add pip packages
$PipPackages = @(
    'pillow',
    'xgboost'
)

# Add development pip packages if Development flag is set
if ($Development) {
    $PipPackages += 'elasticsearch==6.8.2'
    $PipPackages += 'elasticsearch-dsl==6.4.0'
}

if ($PipPackages.Count -gt 0) {
    $Yml += '  - pip:'
    foreach ($pkg in $PipPackages) {
        $Yml += "    - $pkg"
    }
}

# Write out environment.yml
$Yml | Set-Content -Path environment.yml -Encoding UTF8
Write-Host "→ Generated environment.yml" -ForegroundColor Green

# ─── 6) Create the environment ───────────────────────────────────────────────
Write-Host "`n▶ Creating environment '$EnvName' with $Solver (this may take a while)…" -ForegroundColor Cyan
& $Solver env create -f environment.yml -v
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Failed to create the environment '$EnvName'. If it already exists, remove it first: conda env remove -n $EnvName" -ForegroundColor Red
    exit 1
}
Write-Host "`n✅ Environment '$EnvName' created." -ForegroundColor Green

# ─── 6.5) The environment's own Python, by full path ───────────────────────
# From here on, python, pip and uv are called by the environment's full path, never through `conda run` + PATH: a PATH that already
# starts with another environment (a VS Code terminal with a selected interpreter, for instance) would send them there. The
# environment's folders are put first on PATH, as `conda activate` does, for the DLLs and for any tool started by pip.
$EnvPrefix = (conda env list --json | Out-String | ConvertFrom-Json).envs |
    Where-Object { (Split-Path $_ -Leaf) -eq $EnvName } | Select-Object -First 1
$Py = if ($EnvPrefix) { Join-Path $EnvPrefix 'python.exe' } else { $null }
if (-not $Py -or -not (Test-Path $Py)) {
    Write-Host "❌ Could not find the Python of environment '$EnvName' (prefix: '$EnvPrefix')." -ForegroundColor Red
    exit 1
}
$env:PATH = @($EnvPrefix, "$EnvPrefix\Library\mingw-w64\bin", "$EnvPrefix\Library\usr\bin", "$EnvPrefix\Library\bin",
              "$EnvPrefix\Scripts", "$EnvPrefix\bin", $env:PATH) -join ';'
Write-Host "→ Environment prefix: $EnvPrefix" -ForegroundColor Cyan

# ─── 7) Install PyTorch ─────────────────────────────────────────────────────
# uv picks the PyTorch build that matches the driver: the newest CUDA index the driver supports on NVIDIA machines, the CPU build
# otherwise. A fixed index ages (the cu128 index stopped at PyTorch 2.11). torchaudio is not installed: TipTorch does not use it, and
# its last release would hold PyTorch back.
Write-Host "`n→ Installing PyTorch, with the build that uv picks for this machine…" -ForegroundColor Cyan
& $Py -m pip install uv
if ($LASTEXITCODE -eq 0) {
    & $Py -m uv pip install --python $Py torch torchvision --torch-backend=auto
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Failed to install PyTorch." -ForegroundColor Red
    exit 1
}
Write-Host "✅ Successfully installed PyTorch." -ForegroundColor Green

if ($CudaPresent) {
    # Verify CUDA installation
    Write-Host "→ Verifying PyTorch CUDA installation…" -ForegroundColor Cyan
    $env:KMP_DUPLICATE_LIB_OK = "TRUE"
    $CudaCheck = & $Py -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'Device count: {torch.cuda.device_count()}')" 2>&1
    if ($CudaCheck -match "CUDA available: True") {
        Write-Host "✅ PyTorch CUDA verification successful." -ForegroundColor Green
        Write-Host "   $CudaCheck" -ForegroundColor Gray
    } else {
        Write-Host "❌ PyTorch was installed, but CUDA is not available. Output:" -ForegroundColor Red
        Write-Host "   $CudaCheck" -ForegroundColor Gray
        Write-Host "   Refusing to silently continue with CPU PyTorch on a CUDA machine." -ForegroundColor Red
        exit 1
    }
}

# Development packages that need PyTorch: from PyPI, on top of the PyTorch above (their conda-forge builds bring conda's own PyTorch)
if ($Development) {
    Write-Host "→ Installing torchmetrics and pytorch-model-summary…" -ForegroundColor Cyan
    & $Py -m pip install torchmetrics pytorch-model-summary
    if ($LASTEXITCODE -ne 0) {
        Write-Host "⚠️  Failed to install torchmetrics / pytorch-model-summary, but continuing…" -ForegroundColor Yellow
    }
}

# ─── 7.5) Install CUDA Python bindings and CuPy ────────────────────────────
Write-Host "`n" -NoNewline
if ($CudaPresent) {
    # cuda-python and the CuPy wheel must match the CUDA major version of PyTorch: PyTorch requires cuda-bindings of its own CUDA
    # major (cu12x: <13), and CuPy uses PyTorch's CUDA libraries (nvrtc, cuBLAS, cuFFT)
    $TorchCudaMajor = (& $Py -c "import torch; print(torch.version.cuda.split('.')[0])" | Select-Object -Last 1).Trim()
    Write-Host "→ Installing CUDA Python bindings for CUDA $TorchCudaMajor.x…" -ForegroundColor Cyan
    & $Py -m pip install "cuda-python==$TorchCudaMajor.*"

    Write-Host "→ Installing CuPy for CUDA $TorchCudaMajor.x…" -ForegroundColor Cyan
    & $Py -m pip install "cupy-cuda${TorchCudaMajor}x"
} else {
    Write-Host "→ CUDA not available, skipping CuPy installation" -ForegroundColor Yellow
}

if ($LASTEXITCODE -eq 0 -and $CudaPresent) {
    Write-Host "✅ Successfully installed CuPy." -ForegroundColor Green
} elseif ($CudaPresent) {
    Write-Host "⚠️ Failed to install CuPy, but continuing…" -ForegroundColor Yellow
}

# ─── 8) Install pytorch-minimize, prefer pip then fallback to GitHub ────────
if (-not (conda info --envs | Select-String "$EnvName")) {
    Write-Host "❌ Environment $EnvName not found. Something went wrong." -ForegroundColor Red
    exit 1
}

Write-Host "`n→ Attempting to install 'pytorch-minimize' from PyPI…" -ForegroundColor Cyan
& $Py -m pip install pytorch-minimize

if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Successfully installed 'pytorch-minimize' from PyPI." -ForegroundColor Green
} else {
    Write-Host "⚠️  'pytorch-minimize' not found on PyPI or installation failed. Falling back to GitHub…" -ForegroundColor Yellow

    if (-not (Test-Path "../pytorch-minimize")) {
        Write-Host "→ Cloning pytorch-minimize to ../pytorch-minimize…" -ForegroundColor Cyan
        git clone https://github.com/rfeinman/pytorch-minimize.git ../pytorch-minimize
    } else {
        Write-Host "→ Found existing pytorch-minimize at ../pytorch-minimize" -ForegroundColor Green
    }
    Write-Host "→ Installing 'pytorch-minimize' from local Git repository at ../pytorch-minimize…" -ForegroundColor Cyan
    & $Py -m pip install -e ../pytorch-minimize

    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Successfully installed 'pytorch-minimize' from GitHub." -ForegroundColor Green
    } else {
        Write-Host "❌ Failed to install 'pytorch-minimize' from GitHub." -ForegroundColor Red
        exit 1
    }
}

# ─── 8.5) Install tiptorch package in editable mode ─────────────────────────
Write-Host "`n→ Installing tiptorch package in editable (development) mode…" -ForegroundColor Cyan
& $Py -m pip install -e .

if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Successfully installed tiptorch in editable mode." -ForegroundColor Green
} else {
    Write-Host "❌ Failed to install tiptorch." -ForegroundColor Red
    exit 1
}

# ─── 8.6) Set KMP_DUPLICATE_LIB_OK for Intel MKL + PyTorch compatibility ────
if ($IntelCPU) {
    Write-Host "`n→ Setting KMP_DUPLICATE_LIB_OK=TRUE to prevent OpenMP conflicts…" -ForegroundColor Cyan
    conda env config vars set -n $EnvName KMP_DUPLICATE_LIB_OK=TRUE
    Write-Host "✅ Environment variable configured (will take effect on next activation)." -ForegroundColor Green
}

# ─── 9) Verification ─────────────────────────────────────────────────────────
Write-Host "`n→ Verifying numerical libraries…" -ForegroundColor Cyan
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
& $Py -c @"
import sys
print('Python:', sys.version)

try:
    import numpy as np
    print('NumPy:', np.__version__)
    try:
        np.show_config()
    except Exception as exc:
        print('NumPy show_config failed:', exc)
except Exception as exc:
    print('NumPy import failed:', exc)

try:
    import scipy
    print('SciPy:', scipy.__version__)
except Exception as exc:
    print('SciPy import failed:', exc)

try:
    import sklearn
    print('scikit-learn:', sklearn.__version__)
except Exception as exc:
    print('scikit-learn import failed:', exc)

try:
    import torch
    print('PyTorch:', torch.__version__)
    print('Torch CUDA available:', torch.cuda.is_available())
    print('Torch CUDA version:', torch.version.cuda)
    print('Torch CUDA device count:', torch.cuda.device_count())
    if torch.cuda.is_available():
        print('Torch CUDA device 0:', torch.cuda.get_device_name(0))
except Exception as exc:
    print('PyTorch import failed:', exc)
"@

Write-Host "`n🎉 Environment setup complete!" -ForegroundColor Green
Write-Host "   To start using it, run: `n     conda activate $EnvName" -ForegroundColor Green