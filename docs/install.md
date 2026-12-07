# Installation

MicroTuzka needs Python 3.10 or later. The models are bundled; nothing is downloaded at
run time.

## One-line install

The simplest way. One line installs [uv](https://docs.astral.sh/uv/) if it is missing, then
the newest MicroTuzka release with its own Python 3.12, and puts `microtuzka` on your
`PATH`:

```bash
curl -LsSf https://moravianlibrary.github.io/MicroTuzka/install.sh | sh
```

On Windows:

```bat
powershell -ExecutionPolicy ByPass -c "irm https://moravianlibrary.github.io/MicroTuzka/install.ps1 | iex"
```

For the GPU runtime on x86-64 Linux, set `MICROTUZKA_GPU=1`:

```bash
curl -LsSf https://moravianlibrary.github.io/MicroTuzka/install.sh | MICROTUZKA_GPU=1 sh
```

This needs the NVIDIA driver (580 or newer) and downloads several gigabytes. The GPU build
goes into its own environment in `~/.local/share/microtuzka/gpu`, and `microtuzka` then
points at it; CPU mode still works from that build. There is one `microtuzka` command:
running the line again with or without `MICROTUZKA_GPU` switches between the two builds.
See [GPU mode](gpu.md) for the first start.

Open a new terminal afterwards. Rerunning the line upgrades to the newest release; set
`MICROTUZKA_VERSION=v1.0.0` first to install a specific tag. The scripts
([`install.sh`](install.sh), [`install.ps1`](install.ps1)) only wrap uv, as
[TuzkaOCR's do](https://moravianlibrary.github.io/TuzkaOCR/install/#install-with-uv).
Intel Macs are not supported; use the [Docker image](docker.md) there. The Windows script
installs the CPU build only.

## CPU install from a checkout

```bash
git clone https://github.com/moravianlibrary/MicroTuzka.git
cd MicroTuzka
python3 -m venv .venv && source .venv/bin/activate
pip install .
microtuzka --version
```

To run from the checkout without installing, use `python -m microtuzka` in place of
`microtuzka`.

## GPU install from a checkout

The GPU runtime uses CUDA 13 wheels and needs NVIDIA driver 580 or newer. Install it in its
own environment: the CPU and GPU builds of ONNX Runtime provide the same Python module and
cannot be installed together.

```bash
python3 -m venv .venv-gpu && source .venv-gpu/bin/activate
pip install --upgrade pip
pip install -r requirements-gpu.txt
pip install --no-deps .
microtuzka scans/ --device gpu --out-dir results
```

`requirements-gpu.txt` pins ONNX Runtime GPU 1.31.0, CuPy 14.2.0, TensorRT 10.16.1.11 and
cuDNN 9.27.0.42. See [GPU mode](gpu.md) for what happens on first start and how to tune it.

## Containers

See [Docker](docker.md).
