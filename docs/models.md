# Models and results

## What ships in the package

| File | Name | Purpose | SHA-256 |
|---|---|---|---|
| `dec-crayon-v1.onnx` | Crayon v1 | Line detector, FP32, 2.4 MB. | `c878fd8cd1da772a6dae525afee6443575b1ed4079333e31bdfc9dd64c32b9c5` |
| `rec-chalk-v1.onnx` | Chalk v1 | Print recognizer, int8, 1.4 MB. Used on CPU. | `18c25f46b90d4f9ef5169472cfc29ded90634ed5477b93ec4473331cbe8edf91` |
| `rec-chalk-v1.fp32.onnx` | Chalk v1 | The same weights in full precision, 5.0 MB. Used on GPU. | `43932bc59b239bd796075f0ffb23f77a09bc20db336b96cf2125d22eb3886acc` |
| `vocab.json` | — | 233-character recognizer vocabulary. | `ca5323483ade9e5301fd04036cd487e7b2b8e3241a76a4487dfc3b4234dfcc9f` |

There are no domains to choose from: one detector and one recognizer, for printed text.
For the TuzkaOCR models and domains see
[TuzkaOCR: Models and domains](https://moravianlibrary.github.io/TuzkaOCR/models/).

## Speed

CPU, 14-core desktop processor (6 performance and 8 efficiency cores), one single-threaded
worker per core, image decoding included:

| Workers | 1 | 4 | 6 | 14 |
|---|---:|---:|---:|---:|
| Book pages per second | 1.76 | 5.85 | 8.12 | 11.40 |

GPU, one RTX 5060 Ti 16 GB on a 14-core host, default settings:

| Path | Measured | Owners | 320 book pages | 160 newspaper pages |
|---|---|---:|---:|---:|
| CLI on a folder | 2026-12-04, 14 GB of the card free | 3 | 49.3 pages/s | 5.7 pages/s |
| CLI on a folder | 2026-10, whole card free | 4 | 50.7 pages/s | 8.4 pages/s |
| HTTP API, asynchronous jobs | 2026-10, whole card free | 4 | 50.1 pages/s | 9.1 pages/s |

Book pages keep the GPU busy. Dense newspaper pages are limited by the CPU work around it,
so their rate depends more on the host and on the number of owners.

## GPU and CPU agreement

GPU output compared with the CPU pipeline running the same FP32 recognizer, 320 book pages,
last reproduced on 2026-12-04:

| GPU path | Identical lines | Identical word text and box | Word-bag F1 against CPU |
|---|---:|---:|---:|
| TensorRT, FP16 recognizer (default) | 99.50% | 99.46% | 0.9993 |
| CUDA FP32 | 99.86% | 99.51% | 0.9998 |

## Licensing

The model files and vocabulary are licensed under CC BY-NC-SA 4.0, the source code under
Apache-2.0. See `microtuzka/models/LICENSE` and `NOTICE`.
