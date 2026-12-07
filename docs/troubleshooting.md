# Troubleshooting

For installation problems with Python, virtual environments or Docker in general, see
[TuzkaOCR: Troubleshooting](https://moravianlibrary.github.io/TuzkaOCR/troubleshooting/).
The table below covers what is specific to MicroTuzka.

## Input and quality

| Problem | What to check |
|---|---|
| "No supported images" | Use `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff` or `.jp2`. |
| Rotated scan reads as garbage | MicroTuzka does not detect orientation. Rotate the page first, or use TuzkaOCR. |
| Mastheads or decorative lettering are missed | Display type is a known weak spot. |
| Handwriting, kramarky, show-through, low contrast | Out of scope; use TuzkaOCR. |
| Faded or streaked scan gives missing lines or mixed-up columns | MicroTuzka works best on clean, evenly printed pages and does not correct contrast. Rescan, or use TuzkaOCR. |
| Newspaper advert page is read in an odd order | Dense advert layouts are a known weak spot; running text and front pages are read more reliably. |
| A very long line is cut | Line crops wider than 3,400 pixels are split at gaps; a word may cross a split. |

## ALTO and NDK validation

| Finding | Fix |
|---|---|
| Missing agency | Set `MICROTUZKA_ALTO_AGENCY`, `--agency` or the API `agency` field. |
| Missing font size or `TextStyle` | Set the DPI or the page width; the image records no usable resolution. |
| Missing `FONTSTYLE` | Expected; MicroTuzka has no font-style classifier. |

## Service

| Problem | What to check |
|---|---|
| `/healthz` answers `503` | Models failed to load, or GPU engines are still building. Read the startup log. |
| `401` | Send the configured key in `X-API-Key`. |
| `413` | The upload is larger than `MICROTUZKA_MAX_UPLOAD_BYTES`. |
| `422` on upload | The file is not a readable JPEG, PNG, TIFF or JPEG 2000 image, has more pixels than `MICROTUZKA_MAX_IMAGE_PIXELS`, or the `domain` is not a print domain. |
| `400` on upload | A feature MicroTuzka does not have was requested (`fmt=page`, `fmt=pdf`, a PDF file), or a field value is invalid. The message says which. |
| `503` on upload | Workers and queue are full; retry after the `Retry-After` delay. |
| Job `failed` | Read `error` from `GET /api/v1/status/{job_id}`. |

## GPU

| Problem | What to check |
|---|---|
| No CUDA device or provider | Install `requirements-gpu.txt`, give the container GPU access, use driver 580 or newer. |
| Warning: falling back to CUDA FP32 | TensorRT is missing or could not build an engine. It still works, but slower. |
| Much slower than expected | Look for the startup warning about free GPU memory: on a shared card MicroTuzka starts fewer owners. Free the card and restart. |
| Out-of-memory page failures | Reduce `--gpu-owners`, then `--gpu-in-flight` or `--gpu-memory-budget-mib`. See [Memory sizing](gpu.md#memory-sizing). |
| First start takes minutes | TensorRT is building engines. Keep `MICROTUZKA_TRT_CACHE_DIR` persistent so it happens once. |
| Cannot write the TensorRT cache or JPEG uploads | Make `MICROTUZKA_TRT_CACHE_DIR` and `TMPDIR` writable. |

## Still stuck?

Write to the contacts on the [overview page](index.md#contact).
