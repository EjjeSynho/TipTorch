# TipTorch

> **⚠️ Work in progress:** TipTorch is under active development. APIs, examples and features may change without notice.

TipTorch is a differentiable, GPU-accelerated simulator of adaptive optics (AO) point spread functions (PSFs), built on PyTorch. It predicts the PSF of an observation from its AO telemetry, fits it to the point sources in the data, and models whole fields over the full spectrum.

- Differentiable PSF simulation of many wavelengths and sources in parallel, on the GPU
- PSF prediction from AO telemetry with a machine-learned calibrator
- Fast PSF fitting to observed data
- SCAO, SLAO, LTAO and MCAO; compatible with [astro-TIPTOP](https://github.com/astro-tiptop/TIPTOP) configurations
- Validated on VLT/MUSE Narrow-Field Mode and VLT/SPHERE-IRDIS on-sky data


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

Activate the environment and start Jupyter:

```bash
source .venv/bin/activate        # uv or pip (Windows: .venv\Scripts\activate)
conda activate TipTorch          # conda
jupyter lab
```

Then open the notebooks in [examples/](examples/). In VS Code, select the environment's interpreter instead.


## Updating

```bash
git pull
uv pip install -e . --torch-backend=auto   # uv
pip install -e .                           # conda or pip, in the activated environment
```


## Settings and data

On first use, TipTorch downloads instrument files and calibrator weights into `~/.tiptorch`; set the `TIPTORCH_CACHE` environment variable to use another folder. The `project_config.json` file there selects the device (`"cuda:0"`, `"cuda:1"`, ... or `"cpu"`).


## License

This project is licensed under the [MIT License](LICENSE).
