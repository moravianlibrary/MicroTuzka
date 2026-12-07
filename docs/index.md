# MicroTuzka

MicroTuzka is the small, fast sibling of
[TuzkaOCR](https://moravianlibrary.github.io/TuzkaOCR/). It reads standard printed pages
only, and returns ALTO XML, PAGE XML or plain text. It runs on CPU by default
and has an optional NVIDIA GPU runtime built for throughput.

TuzkaOCR remains the main project. MicroTuzka shares its output conventions, so these pages
cover only what is different and link to the TuzkaOCR documentation for the rest.

## MicroTuzka or TuzkaOCR?

| | MicroTuzka | TuzkaOCR |
|---|---|---|
| Material | Upright, ordinary printed pages | Print, kramarky broadsheets, handwriting, Kurrent |
| Models | 2.4 MB detector, 1.4 MB recognizer | About 13 MB per domain |
| CPU speed, 4 cores | 5.9 pages/s | 2.5 pages/s |
| GPU speed, one RTX 5060 Ti | about 50 book pages/s |
| Output | ALTO 4.4 (NDK profile), PAGE XML, text | ALTO, PAGE XML, searchable PDF, text |
| Orientation, contrast fix, show-through filter, line roles, PDF input | No | Yes |

Use MicroTuzka when the pages are clean print and volume matters. Use TuzkaOCR for
everything else.

!!! note "Works best on clean scans"
    MicroTuzka has no contrast correction. On faded, streaked or low-contrast pages it
    loses lines and can put columns in the wrong reading order. Dense newspaper advert
    pages are read less reliably than running text.
## Quickstart


```bash
curl -LsSf https://moravianlibrary.github.io/MicroTuzka/install.sh | sh
microtuzka scan.jp2 --out-dir results
```

Open a new terminal between the two lines. [Installation](install.md) has the Windows
line, the GPU switch and installing from a checkout.

This writes `results/scan.alto.xml` and `results/scan.txt`.

## Where to go next

| If you want to | Read |
|---|---|
| Install it | [Installation](install.md) |
| OCR files and folders | [CLI](cli.md) |
| OCR pages over HTTP, with the same API as TuzkaOCR | [HTTP API](api.md) |
| Deploy it as a service | [Docker](docker.md) |
| Run it on a GPU | [GPU mode](gpu.md) |
| Change limits or ALTO metadata | [Configuration](configuration.md) |
| See what the models are and how they score | [Models and results](models.md) |
| Parse the output | [Output formats](output-formats.md) |
| Fix something that broke | [Troubleshooting](troubleshooting.md) |

## Contact

MicroTuzka is developed at the Moravian Library in Brno. Questions, problems and feedback:

- Filip Bím — [filip.bim@mzk.cz](mailto:filip.bim@mzk.cz)
- Martina Dvořáková — [dvorakovam@mzk.cz](mailto:dvorakovam@mzk.cz)

## Licensing

The source code is licensed under the Apache License 2.0. The model artifacts in
`microtuzka/models/` are licensed separately under **CC BY-NC-SA 4.0** — non-commercial use
only. See `LICENSE`, `NOTICE`, and `microtuzka/models/LICENSE` in the repository.
