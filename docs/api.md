# HTTP API

MicroTuzka serves the same HTTP API as TuzkaOCR for everything it can do: the same paths,
form fields, response bodies and status codes. A client written for TuzkaOCR works against MicroTuzka by changing
only the base URL. The full reference, including a complete Python client, is
[TuzkaOCR: HTTP API](https://moravianlibrary.github.io/TuzkaOCR/api/); this page lists only
what differs.

## Starting the server

```bash
uvicorn --factory microtuzka.api.app:create_app --host 0.0.0.0 --port 8000
```

Or use [Docker](docker.md). Models are loaded at startup.

```bash
JOB=$(curl -s -F "image=@page.jpg" -F "fmt=txt" \
        http://localhost:8000/api/v1/process | jq -r .job_id)
curl -s "http://localhost:8000/api/v1/status/$JOB"
curl -o result.txt "http://localhost:8000/api/v1/result/$JOB"
```

## Endpoints

| Method | Path | Same as TuzkaOCR? |
|---|---|---|
| `GET` | `/healthz` | Yes, plus `models_ready`; answers `503` while models are loading or if they failed |
| `GET` | `/api/v1/version` | Yes; `domains` is always empty, and the two model filenames are added |
| `POST` | `/api/v1/process` | Yes, with the differences below |
| `GET` | `/api/v1/status/{job_id}` | Yes, without the `orientation_*` fields |
| `GET` | `/api/v1/result/{job_id}` | Yes, including `?which=` |
| `GET` | `/api/v1/models` | Yes, reduced to the one print model pair |
| `POST` `GET` | `/upload`, `/status/{job_id}`, `/download/{job_id}` | Yes, the legacy endpoints |
| `POST` | `/api/v1/process/sync` | MicroTuzka only: process one image and return the result in the same response |

## What differs from TuzkaOCR

| Field or behaviour | In MicroTuzka |
|---|---|
| `domain` | `default`, `print` and `printed` are accepted. Anything else answers `422`: MicroTuzka reads printed pages only. |
| `fmt` | `alto`, `page`, `txt` and `multi` as in TuzkaOCR. `pdf` answers `400`. |
| `which` | `alto`, `page` or `txt`; it works for any job, not only `fmt=multi`. |
| PDF uploads | Answer `400`. |
| `orientation`, `orientation_threshold`, `contrast`, `showthrough`, `role_classifier` | Not part of the API, because MicroTuzka has none of these steps. A client that still sends them is not rejected; the fields are ignored. In particular `orientation=auto` does nothing: a rotated page is read as it arrives. |
| Unreadable or oversized image | Rejected at upload with `422`, instead of becoming a failed job. |
| Extra form fields | `dpi`, `page_width_mm`, `agency` and `lang` override the ALTO settings for one request; see [Configuration](configuration.md#alto-output). |
| Authentication | One shared key in `MICROTUZKA_API_KEY`, sent as `X-API-Key`. Per-caller key files are not available. |
| Results | Kept in memory, one hour by default, and lost on restart. |

The image type is detected from the file content, so the upload filename does not need an
extension.

## Synchronous endpoint

```bash
curl -F image=@page.jp2 -F fmt=page http://localhost:8000/api/v1/process/sync
```

It takes the same fields as `/api/v1/process` and shares its workers and queue; when they
are full it answers `503` with `Retry-After: 5`. A page that fails during OCR answers `500`.

## Limits

Defaults are 40 MB per upload, 100 million pixels per image, two workers and eight queued
jobs. Every limit is a setting in [Configuration](configuration.md). In
[GPU mode](gpu.md#gpu-and-the-api) the capacity follows the number of GPU owners.

## Earlier MicroTuzka paths

`/health`, `/version`, `POST /api/v1/jobs`, `GET /api/v1/jobs/{job_id}` and
`GET /api/v1/jobs/{job_id}/result?format=` from MicroTuzka development builds before 1.0 still
work. New clients should use the TuzkaOCR paths above.
