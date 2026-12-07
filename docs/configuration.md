# Configuration

Settings come from environment variables and from a `microtuzka.env` file, looked up in the
current directory first and then in the package root. A variable already set in the
environment wins over the file. GPU settings are on the [GPU mode](gpu.md#settings) page.

## Compute and limits

| Variable | Default | Effect |
|---|---:|---|
| `MICROTUZKA_DEVICE` | `cpu` | `cpu` or `gpu` |
| `MICROTUZKA_THREADS` | `1` | ONNX Runtime threads per worker |
| `MICROTUZKA_WORKERS` | `2` | API page workers; the CLI uses `--workers` instead |
| `MICROTUZKA_QUEUE_SIZE` | `8` | Jobs that may wait in addition to the active ones |
| `MICROTUZKA_MAX_UPLOAD_BYTES` | `40000000` | Largest upload |
| `MICROTUZKA_MAX_IMAGE_PIXELS` | `100000000` | Largest image, width × height; checked from the file header before decoding |
| `MICROTUZKA_RESULT_TTL_SECONDS` | `3600` | How long finished jobs are kept |
| `MICROTUZKA_MAX_RETAINED_JOBS` | `1000` | Most finished jobs kept in memory; oldest go first |
| `MICROTUZKA_API_KEY` | empty | Shared key required in `X-API-Key` when set |

## ALTO output

These have the same meaning as the matching `TUZKAOCR_ALTO_*` settings; see
[TuzkaOCR: ALTO output](https://moravianlibrary.github.io/TuzkaOCR/configuration/#alto-output)
for what each one changes in the file.

| Variable | Default | Effect |
|---|---:|---|
| `MICROTUZKA_ALTO_AGENCY` | empty | Institution running the OCR, written as `processingAgency`. Required for NDK ingest. |
| `MICROTUZKA_ALTO_DPI` | `0` | Scan resolution for `FONTSIZE`; `0` reads it from the image |
| `MICROTUZKA_ALTO_PAGE_WIDTH_MM` | `0` | Physical page width; the resolution is derived from it when the image records none |
| `MICROTUZKA_ALTO_LANG` | `ces` | Language tag. MicroTuzka does not detect the language. |
| `MICROTUZKA_ALTO_FONTFAMILY` | `Unknown` | Typeface written as `TextStyle/@FONTFAMILY` |

Resolution is taken from the configured DPI, then the image metadata, then the page width.
Metadata below 100 dpi or above 20,000 dpi is ignored. With no usable resolution the ALTO
has no `TextStyle` or `FONTSIZE`. The CLI and the API can override these per run or per
request.

## Models

| Variable | Default | Effect |
|---|---:|---|
| `MICROTUZKA_MODEL_DIR` | bundled `microtuzka/models/` | Directory holding the model files |
| `MICROTUZKA_DETECTOR_MODEL` | `dec-crayon-v1.onnx` | Detector filename |
| `MICROTUZKA_RECOGNIZER_MODEL` | `rec-chalk-v1.onnx` | CPU recognizer filename |
| `MICROTUZKA_VOCAB_MODEL` | `vocab.json` | Recognizer vocabulary |

A replacement detector must declare `det_contract=core`, `output_stride=1` and a positive
`target_line_height_px` in its ONNX metadata.
