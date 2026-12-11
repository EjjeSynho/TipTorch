# TipTorch

<img src="extras/intro_picture.svg" alt="TipTorch overview" width="100%">

> **⚠️ Work in progress:** TipTorch is under active development. APIs, examples and features may change without notice.

**TipTorch** is a fast, differentiable, physics-based simulator of adaptive optics (AO)-corrected astronomical observations, developed within the [astro-TIPTOP](https://github.com/astro-tiptop/TIPTOP) project. It provides a unified framework for point spread function (PSF) simulation, prediction, and reconstruction.

## Key features

- **High performance.** GPU-accelerated, batched computations enable efficient simulations across multiple sources, field positions, and wavelengths, including crowded stellar fields observed with integral field units (IFUs).

- **Physical fidelity.** The physics-based model can be calibrated against instrumental data and on-sky observations, enabling direct PSF prediction from instrument telemetry and atmospheric conditions. TipTorch has been calibrated and validated on on-sky data from VLT/MUSE Narrow-Field Mode and VLT/SPHERE-IRDIS.

- **PSF prediction and reconstruction.** TipTorch supports both forward PSF prediction and joint PSF fitting across multiple sources and wavelengths, enabling accurate PSF estimation for downstream scientific analysis and image post-processing.

- **Differentiability.** The PyTorch-based backend provides automatic differentiation through the simulation pipeline, enabling efficient gradient-based optimization, physical parameter estimation, and model calibration.

- **Versatility.** TipTorch supports SCAO, SLAO, LTAO, and MCAO correction schemes and maintains broad compatibility with TIPTOP configuration files.

## Installation

You install TipTorch as a copy of this repository and work inside it. You need [git](https://git-scm.com/downloads) and, for usable speed, an NVIDIA GPU (on macOS, TipTorch runs on the CPU only). First get the code:

```bash
git clone https://github.com/EjjeSynho/TipTorch.git
cd TipTorch
```

Then install it in one of three ways, from the `TipTorch` folder (click an option to expand it).

<details open>
<summary><b>Option 1: uv (recommended)</b>: the fastest, needs neither Python nor conda</summary>

[uv](https://docs.astral.sh/uv/) brings its own Python, and `--torch-backend=auto` picks the PyTorch build that matches your GPU driver. Install uv once per computer and open a new terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                                      # Linux / macOS
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
```

then install TipTorch into `TipTorch/.venv`:

```bash
uv venv --python 3.12
uv pip install -e . --torch-backend=auto
```

Avoid `uv run` and `uv sync`: they reinstall PyTorch without this GPU selection. If it happens, repeat the last command.

</details>

<details>
<summary><b>Option 2: conda</b>: optimized math libraries (Intel MKL, AMD AOCL) and CuPy</summary>

The setup scripts create a conda environment named `TipTorch`, with CuPy on GPU machines. On Intel CPUs they use Intel MKL. On AMD CPUs under Linux they use AMD's AOCL builds of NumPy and SciPy when you have downloaded them (`--help` lists the files), and OpenBLAS otherwise. Add `--development` (`-Development` on Windows) for development tools; `--help` (`Get-Help .\setup_env_Windows.ps1` on Windows) lists all the options.

```bash
./setup_env_Linux_MacOS_WSL.sh       # Linux / macOS / WSL
.\setup_env_Windows.ps1              # Windows PowerShell
```

</details>

<details>
<summary><b>Option 3: pip</b>: with your own Python</summary>

With Python 3.11 or newer, in a virtual environment; pick the PyTorch build for your system on [pytorch.org](https://pytorch.org/get-started/locally/):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

</details>


## Getting started

The examples in [examples/](examples/) walk through the analysis of a MUSE NFM observation:

- [MUSE_quasar_example.py](examples/MUSE_quasar_example.py): a lensed quasar, from the PSF prediction and fit to the spectra, PSFs and FITS products of the sources;
- [MUSE_OB_example.ipynb](examples/MUSE_OB_example.ipynb): a field of galaxies with one point source.

Set the paths to your files at the top of each example (`data_folder` and the file names). In your own scripts and notebooks, the same import works from any folder:

```python
from tiptorch.MUSE import MUSEObservation
```

The `.py` example is made of cells (`#%%`). In VS Code, with the Python and Jupyter extensions, select the environment's interpreter and click "Run Cell" above each cell. The notebook opens in VS Code as well, or in Jupyter Lab:

```bash
source .venv/bin/activate        # uv or pip (Windows: .venv\Scripts\activate)
conda activate TipTorch          # conda
jupyter lab
```


## Updating

```bash
git pull
uv pip install -e . --torch-backend=auto   # uv
pip install -e .                           # conda or pip, in the activated environment
```

The instrument files and calibrators in `~/.tiptorch` update by themselves: TipTorch checks for new versions when it is imported, once a day.

Keep your own notebooks and scripts in a `research/` folder of the repository (create it; copy an example there to start from): git
ignores it, so `git pull` never touches or conflicts with them. A notebook of `examples/` edited in place can block the update.


## Settings and data

On first use, TipTorch downloads instrument files and calibrator weights into `~/.tiptorch`; set the `TIPTORCH_CACHE` environment variable to use another folder. The `project_config.json` file there selects the device (`"cuda:0"`, `"cuda:1"`, ... or `"cpu"`); `"update_resources": false` keeps the installed files as they are.


## License

This project is licensed under the [MIT License](LICENSE).
