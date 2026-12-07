# MicroTuzka

MicroTuzka is the small, fast sibling of [TuzkaOCR](https://github.com/moravianlibrary/TuzkaOCR).
It reads standard printed pages only and returns ALTO 4.4 (Czech NDK profile), PAGE XML, or
plain text. It runs on CPU by default and has an optional NVIDIA GPU runtime built
for throughput: about 50 book pages per second on one RTX 5060 Ti. Its HTTP API is the same as
TuzkaOCR's, so a client can switch by changing the base URL.

It does not detect page orientation, fix contrast, filter non-text regions, or read
handwriting. Use TuzkaOCR for those.

It works best on clean, evenly printed scans. Faded, streaked or low-contrast pages lose
lines and can come out in the wrong reading order, and dense advert pages are read less
reliably than running text.

Documentation: <https://moravianlibrary.github.io/MicroTuzka/>

## Quick start

```sh
curl -LsSf https://moravianlibrary.github.io/MicroTuzka/install.sh | sh
microtuzka scan.jp2 --out-dir results --format alto,txt,page
```

Add `MICROTUZKA_GPU=1` before `sh` to install the GPU runtime on Linux. Installing from a
checkout and the Windows line are in the
[installation guide](https://moravianlibrary.github.io/MicroTuzka/install/).

Run the API from the published image:

```sh
docker run -d -p 8000:8000 ghcr.io/moravianlibrary/microtuzka:1.0.0
curl -F image=@scan.jp2 -F fmt=txt http://localhost:8000/api/v1/process/sync
```

Run on a GPU (CUDA 13, NVIDIA driver 580 or newer):

```sh
pip install -r requirements-gpu.txt
pip install --no-deps .
microtuzka scans/ --device gpu --out-dir results
```

See the documentation for [installation](docs/install.md), the [CLI](docs/cli.md), the
[HTTP API](docs/api.md), [Docker](docs/docker.md), [GPU mode](docs/gpu.md) and
[measured results](docs/models.md).

## License

Source code is Apache-2.0. Bundled models and vocabulary are CC BY-NC-SA 4.0; see
[NOTICE](NOTICE) and the [model license](microtuzka/models/LICENSE).
