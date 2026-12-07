# GPU mode

The GPU runtime is what MicroTuzka is built for when volume matters: on one RTX 5060 Ti
16 GB it measured about 50 book pages per second. It is optional; the CPU install stays
the default. Install it as described in [Installation](install.md#one-line-install) or use the
[GPU container](docker.md#gpu-service).

```bash
microtuzka scans/ --device gpu --out-dir results
MICROTUZKA_DEVICE=gpu uvicorn --factory microtuzka.api.app:create_app --port 8000
```

## How it runs

- **Providers.** TensorRT is the default, with an FP16 recognizer and an FP32 detector. If
  TensorRT is missing or fails to initialise, MicroTuzka logs a warning and uses CUDA FP32,
  which is slower. If there is no usable GPU it stops with an error; it never falls back to
  CPU silently.
- **First start.** TensorRT builds its engines for your GPU on the first start, which takes
  from under a minute to several minutes. They are cached in `MICROTUZKA_TRT_CACHE_DIR`;
  keep that directory writable and persistent.
- **Owners.** Work is spread over long-lived *owner* processes, each with its own engines
  and CPU workers. More owners means more throughput and more GPU memory.
- **Failures.** A failed batch is retried page by page, so one bad page fails alone.

## Memory sizing

At startup MicroTuzka reads how much GPU memory is **free at that moment** and sizes itself
for it: about one owner per 3,840 MiB, up to four, and a memory limit per owner. On a card
shared with other workloads it therefore starts fewer owners instead of running out of
memory, and logs a warning with the free and total memory. Fewer owners means lower speed.

Two things are not covered:

- `--gpu-owners` set by hand is used as given.
- Memory another process takes after startup is not tracked.

If pages fail with out-of-memory errors, reduce `--gpu-owners` first, because each owner's
TensorRT engines sit outside the memory limit. Then lower `--gpu-in-flight` or
`--gpu-memory-budget-mib`.

## Settings

Every setting is a CLI option and an environment variable. `0` means automatic.

| CLI option | Environment variable | Default | Purpose |
|---|---|---:|---|
| `--device` | `MICROTUZKA_DEVICE` | `cpu` | `cpu` or `gpu` |
| `--gpu-owners` | `MICROTUZKA_GPU_OWNERS` | automatic | GPU owner processes |
| `--gpu-workers-per-owner` | `MICROTUZKA_GPU_WORKERS_PER_OWNER` | automatic | CPU workers per owner, up to four |
| `--gpu-batch-pages` | `MICROTUZKA_GPU_BATCH_PAGES` | `2` | Pages per batch; large pages are capped at two |
| `--gpu-in-flight` | `MICROTUZKA_GPU_IN_FLIGHT` | `10` | Overlapping batches per owner |
| `--gpu-memory-limit-mib` | `MICROTUZKA_GPU_MEMORY_LIMIT_MIB` | automatic | CuPy and ONNX Runtime memory limit per owner |
| `--gpu-memory-budget-mib` | `MICROTUZKA_GPU_MEMORY_BUDGET_MIB` | automatic | Estimated in-flight page memory per owner; 90% of the limit |
| `--gpu-trt-workspace-mib` | `MICROTUZKA_GPU_TRT_WORKSPACE_MIB` | `1024` | TensorRT build workspace per engine |
| `--gpu-provider` | `MICROTUZKA_GPU_PROVIDER` | `tensorrt` | `tensorrt` or `cuda` |
| `--gpu-detector-precision` | `MICROTUZKA_GPU_DETECTOR_PRECISION` | `fp32` | `fp32` or `fp16`, TensorRT only |
| `--gpu-recognizer-precision` | `MICROTUZKA_GPU_REC_PRECISION` | `fp16` | `fp32` or `fp16`, TensorRT only |
| `--gpu-recognizer-model` | `MICROTUZKA_GPU_RECOGNIZER_MODEL` | `rec-chalk-v1.fp32.onnx` | Recognizer file for the GPU path |
| `--gpu-trt-cache-dir` | `MICROTUZKA_TRT_CACHE_DIR` | `~/.cache/microtuzka/trt` | TensorRT engine cache; follows `XDG_CACHE_HOME` |
| `--gpu-opencv-threads` | `MICROTUZKA_GPU_OPENCV_THREADS` | `1` | OpenCV threads per CPU worker |
| `--gpu-threads` | `MICROTUZKA_GPU_THREADS` | `1` | ONNX Runtime threads per owner |
| `--gpu-blocking-sync` / `--no-gpu-blocking-sync` | `MICROTUZKA_GPU_BLOCKING_SYNC` | `true` | Blocking CUDA sync, to avoid busy-waiting |
| — | `MICROTUZKA_GPU_STARTUP_TIMEOUT_SECONDS` | `7200` | Longest wait for engines at startup |
| — | `MICROTUZKA_GPU_JOB_TIMEOUT_SECONDS` | `3600` | Longest time for one owner job |

## GPU and the API

Each owner accepts `batch pages × in-flight × 2` pages at once. The API admits
`owners ×` that many active jobs plus `MICROTUZKA_QUEUE_SIZE` waiting ones, then answers
`503`. Queued JPEG uploads are stored under `TMPDIR` (default `/tmp`) until processed and
then deleted; a JPEG that passes the header check but cannot be decoded becomes a failed
job.
