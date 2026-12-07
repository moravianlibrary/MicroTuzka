# Docker

The CPU image is published for every release as `ghcr.io/moravianlibrary/microtuzka`, for
amd64 and arm64, the same way as
[TuzkaOCR's](https://moravianlibrary.github.io/TuzkaOCR/docker/). The GPU image is built
locally from `Dockerfile.gpu`. Both include the models, run as a non-root user (UID 10001)
and have a health check.

## Published image

```bash
docker run -d -p 8000:8000 ghcr.io/moravianlibrary/microtuzka:1.0.0
curl http://localhost:8000/healthz
```

Tags: an exact version (`1.0.0`), the latest patch of a minor version (`1.0`), and `latest`.
Pin an exact version in production. To require an API key, add
`-e MICROTUZKA_API_KEY=your-secret-key`.

## CPU service with Compose

```bash
docker compose up -d
docker compose logs -f microtuzka
curl http://localhost:8000/healthz
```

Compose pulls the published image; set `MICROTUZKA_VERSION` to pin a version. To build from
the checkout instead, use `docker compose up --build -d`, or without Compose:

```bash
docker build -t microtuzka:cpu .
docker run --rm -e MICROTUZKA_API_KEY=replace-me -p 8000:8000 microtuzka:cpu
```

Compose reads settings from `microtuzka.env` next to `docker-compose.yml`; the image itself
does not contain that file. With `docker run`, pass `--env-file` or `-e NAME=value`. The
shipped file leaves the API key empty, so set one before exposing the port. All settings are
listed in [Configuration](configuration.md).

Under Compose the root filesystem is read-only except `/tmp`, and shutdown waits up to
120 seconds for running pages.

## GPU service

This needs the NVIDIA Container Toolkit on the host and driver 580 or newer.

```bash
docker compose --profile gpu up --build -d microtuzka-gpu
curl http://localhost:8001/healthz
```

The GPU service listens on host port 8001 and keeps its TensorRT engines in the named
volume `microtuzka-gpu-trt`. On first start it builds those engines and stays unhealthy
until they are ready; later starts load them from the volume. See [GPU mode](gpu.md).

## Running the CLI in a container

```bash
docker run --rm --gpus all --shm-size=4g --read-only --tmpfs /tmp \
  --mount source=microtuzka-gpu-trt,target=/var/cache/microtuzka/trt \
  --mount type=bind,src="$PWD/scans",dst=/input,readonly \
  --mount type=bind,src="$PWD/results",dst=/results \
  microtuzka:gpu microtuzka /input --out-dir /results
```

For the CPU image drop the `--gpus`, `--shm-size` and cache-volume options and use
`ghcr.io/moravianlibrary/microtuzka:1.0.0`.
