# CLI

`microtuzka` takes a JPEG, PNG, TIFF or JPEG 2000 image, or a folder of them. Folders are
searched recursively and the output keeps the folder-relative paths.

```bash
microtuzka input/page.jp2 --out-dir results
microtuzka input/scans/ --out-dir results --format alto,txt
```

A page named `page.jp2` produces `page.alto.xml` and `page.txt`; with `--format page` it
produces `page.page.xml`. For a folder
the command prints `[i/total]`, the result and an ETA per page. A page that fails does not
stop the run; the command exits with status 1 at the end. Two inputs that would write the
same output file, such as `a.png` and `a.jpg`, are rejected before OCR starts.

## Options

| Option | Meaning |
|---|---|
| `--out-dir DIR` | Output root; default `results`. |
| `--format alto,txt,page` | One or more of `alto`, `txt` and `page`; default `alto,txt`. |
| `--workers N` | Page workers, one model set each. Default: the CPUs available to the process. |
| `--threads N` | ONNX Runtime threads per worker. Default `MICROTUZKA_THREADS` (`1`). One thread per worker is the fast setting. |
| `--device cpu\|gpu` | Default `cpu`. See [GPU mode](gpu.md) for the `--gpu-*` options. |
| `--alto-profile ndk\|basic` | Default `ndk`. |
| `--dpi N` | Scan resolution for ALTO font sizes, `0`–`2400`. `0` reads image metadata, then the page width. |
| `--page-width-mm N` | Physical page width, used to derive the resolution when the image records none. |
| `--agency NAME` | ALTO `processingAgency`; omitted by default. |
| `--lang CODE` | ALTO language tag; default `ces`. |
| `--font-family NAME` | ALTO font family; default `Unknown`. |
| `--source-identifier ID` | Optional ALTO source identifier. |
| `--physical-img-nr N` | Optional page number, 1 or higher. |
| `--detector-model FILE`, `--recognizer-model FILE` | Model filename inside the model directory. |
| `--version` | Print the version. |

Each ALTO option has a matching environment variable; see
[Configuration](configuration.md).
