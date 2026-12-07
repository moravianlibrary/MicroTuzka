from __future__ import annotations

import asyncio
import hmac
import math
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from microtuzka import __version__
from microtuzka.alto import validate_language
from microtuzka.config import Settings
from microtuzka.formats import formatted_result
from microtuzka.images import read_image_dpi
from microtuzka.runtime import decode_upload, image_kind, store_gpu_jpeg_upload
from .jobs import QueueFullError


router = APIRouter()
MEDIA_TYPES = {"alto": "text/xml; charset=utf-8", "txt": "text/plain; charset=utf-8",
               "page": "text/xml; charset=utf-8"}
ALLOWED_FMTS = ("alto", "multi", "page", "txt")
UNAVAILABLE_FMTS = {"pdf": "searchable PDF"}
ALLOWED_WHICH = ("alto", "page", "txt")
PROFILES = ("basic", "ndk")
PRINT_DOMAINS = ("default", "print", "printed")
OTHER_TUZKAOCR_DOMAINS = ("handwritten", "kramarky", "kurrent")


def _settings(request: Request) -> Settings:
    return request.app.state.settings


async def _authorize(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    expected = request.app.state.settings.api_key
    supplied = (x_api_key or "").encode("utf-8")
    if expected is not None and not hmac.compare_digest(supplied, expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _validate_fmt(fmt: str | None) -> str:
    if fmt in (None, ""):
        return "alto"
    if fmt in UNAVAILABLE_FMTS:
        raise HTTPException(
            status_code=400,
            detail=(f"fmt '{fmt}' ({UNAVAILABLE_FMTS[fmt]}) is not available in MicroTuzka; "
                    f"use TuzkaOCR for it. Allowed: {list(ALLOWED_FMTS)}"))
    if fmt not in ALLOWED_FMTS:
        raise HTTPException(status_code=400,
                            detail=f"Unknown fmt '{fmt}'. Allowed: {list(ALLOWED_FMTS)}")
    return fmt


def _validate_which(which: str | None) -> str | None:
    if which in (None, ""):
        return None
    if which not in ALLOWED_WHICH:
        raise HTTPException(status_code=400,
                            detail=f"Unknown which '{which}'. Allowed: {list(ALLOWED_WHICH)}")
    return which


def _validate_domain(domain: str | None) -> None:
    if domain in (None, "") or domain in PRINT_DOMAINS:
        return
    if domain in OTHER_TUZKAOCR_DOMAINS:
        raise HTTPException(
            status_code=422,
            detail=(f"Domain '{domain}' is not available in MicroTuzka, which reads printed "
                    f"pages only; use TuzkaOCR for it. Allowed: {list(PRINT_DOMAINS)}"))
    raise HTTPException(status_code=422,
                        detail=f"Unknown domain '{domain}'. Allowed: {list(PRINT_DOMAINS)}")


def _metadata(profile: str | None, dpi: int | None, page_width_mm: float | None,
              agency: str | None, lang: str | None,
              source_identifier: str | None, physical_img_nr: int | None,
              settings: Settings) -> dict:
    selected_profile = profile or "ndk"
    if selected_profile not in PROFILES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown alto_profile '{profile}'. Allowed: {list(PROFILES)}")
    selected_dpi = settings.alto_dpi if dpi is None else dpi
    if selected_dpi < 0 or selected_dpi > 2400:
        raise HTTPException(status_code=400, detail="dpi must be between 0 and 2400")
    selected_page_width = (settings.alto_page_width_mm if page_width_mm is None
                           else page_width_mm)
    if not math.isfinite(selected_page_width) or selected_page_width < 0:
        raise HTTPException(status_code=400, detail="page_width_mm must be a finite number >= 0")
    if physical_img_nr is not None and physical_img_nr < 1:
        raise HTTPException(status_code=400,
                            detail=f"physical_img_nr must be >=1, got {physical_img_nr}")
    selected_language = lang or settings.alto_language
    try:
        validate_language(selected_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "alto_profile": selected_profile,
        "alto_dpi": selected_dpi,
        "alto_page_width_mm": selected_page_width,
        "alto_agency": settings.alto_agency if agency is None else agency,
        "alto_language": selected_language,
        "source_identifier": source_identifier,
        "physical_img_nr": physical_img_nr,
    }


async def _upload_image(file: UploadFile, settings: Settings,
                        upload_executor=None, file_backed: bool = False):
    filename = Path(file.filename or "page").name
    try:
        content = await file.read(settings.max_upload_bytes + 1)
        if content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="PDF uploads are not available in MicroTuzka; use TuzkaOCR for PDF input")
        store = (settings.device == "gpu" and file_backed
                 and image_kind(content) == "jpg")
        image = await asyncio.get_running_loop().run_in_executor(
            upload_executor, store_gpu_jpeg_upload if store else decode_upload,
            content, filename, settings)
    except OverflowError as exc:
        status = 413 if "bytes" in str(exc) else 422
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await file.close()
    return filename, image, read_image_dpi(content)


def _formatted_response(result: dict, selected_format: str) -> Response:
    return Response(content=formatted_result(result, selected_format),
                    media_type=MEDIA_TYPES[selected_format])


def _health(request: Request):
    ready = request.app.state.runtime.ready()
    payload = {"status": "ok" if ready else "degraded", "version": __version__,
               "custom": False, "models_ready": ready}
    if not ready:
        payload["detail"] = request.app.state.startup_error or "models are not ready"
        return JSONResponse(payload, status_code=503)
    return payload


@router.get("/healthz")
async def healthz(request: Request):
    return _health(request)


@router.get("/health")
async def health(request: Request):
    return _health(request)


def _version(request: Request) -> dict:
    info = request.app.state.runtime.version_info()
    return {"version": info["version"], "custom": False, "default_domain": "print",
            "domains": [], "detector_model": info["detector_model"],
            "recognizer_model": info["recognizer_model"]}


@router.get("/api/v1/version", dependencies=[Depends(_authorize)])
async def version_info(request: Request):
    return _version(request)


@router.get("/version")
async def version(request: Request):
    return _version(request)


@router.get("/api/v1/models", dependencies=[Depends(_authorize)])
async def list_models(request: Request):
    settings = _settings(request)
    info = request.app.state.runtime.version_info()
    files = sorted(path.name for path in settings.model_dir.glob("*.onnx") if path.is_file())
    return {
        "version": info["version"],
        "domains": [],
        "defaults": {"ocr_model": info["recognizer_model"],
                     "layout_model": info["detector_model"]},
        "available": {"ocr_models": [name for name in files if name.startswith("rec-")],
                      "layout_models": [name for name in files if name.startswith("dec-")]},
        "formats": list(ALLOWED_FMTS),
        "selectable_via_domain": list(PRINT_DOMAINS),
    }


async def _submit(request: Request, upload: UploadFile, fmt: str | None, domain: str | None,
                  alto_profile: str | None, dpi: int | None, page_width_mm: float | None,
                  agency: str | None, lang: str | None, source_identifier: str | None,
                  physical_img_nr: int | None) -> str:
    settings = _settings(request)
    selected_format = _validate_fmt(fmt)
    _validate_domain(domain)
    options = _metadata(alto_profile, dpi, page_width_mm, agency, lang, source_identifier,
                        physical_img_nr, settings)
    filename, decoded, image_dpi = await _upload_image(
        upload, settings, request.app.state.upload_executor, file_backed=True)
    options["image_dpi"] = image_dpi
    try:
        return request.app.state.jobs.submit(
            decoded, filename, options, cleanup_upload=isinstance(decoded, Path),
            fmt=selected_format)
    except QueueFullError as exc:
        if isinstance(decoded, Path):
            decoded.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "5"}) from exc
    except Exception:
        if isinstance(decoded, Path):
            decoded.unlink(missing_ok=True)
        raise


@router.post("/api/v1/process", dependencies=[Depends(_authorize)])
async def process_image(
    request: Request,
    image: UploadFile = File(...),
    domain: str | None = Form(None),
    fmt: str | None = Form(None),
    source_identifier: str | None = Form(None),
    alto_profile: str | None = Form(None),
    physical_img_nr: int | None = Form(None),
    dpi: int | None = Form(None),
    page_width_mm: float | None = Form(None),
    agency: str | None = Form(None),
    lang: str | None = Form(None),
):
    job_id = await _submit(request, image, fmt, domain, alto_profile, dpi, page_width_mm,
                           agency, lang, source_identifier, physical_img_nr)
    return {"job_id": job_id, "status": "queued"}


@router.post("/upload", dependencies=[Depends(_authorize)])
async def upload_legacy(
    request: Request,
    file: UploadFile = File(...),
    domain: str | None = Form(None),
    fmt: str | None = Form(None),
    source_identifier: str | None = Form(None),
    alto_profile: str | None = Form(None),
    physical_img_nr: int | None = Form(None),
):
    job_id = await _submit(request, file, fmt, domain, alto_profile, None, None, None, None,
                           source_identifier, physical_img_nr)
    return {"id": job_id}


@router.post("/api/v1/jobs", status_code=202, dependencies=[Depends(_authorize)])
async def submit_job(
    request: Request,
    image: UploadFile = File(...),
    fmt: str | None = Form(None),
    alto_profile: str | None = Form(None),
    dpi: int | None = Form(None),
    page_width_mm: float | None = Form(None),
    agency: str | None = Form(None),
    lang: str | None = Form(None),
    source_identifier: str | None = Form(None),
    physical_img_nr: int | None = Form(None),
):
    job_id = await _submit(request, image, fmt, None, alto_profile, dpi, page_width_mm,
                           agency, lang, source_identifier, physical_img_nr)
    return {"job_id": job_id, "status": "queued", "status_url": f"/api/v1/jobs/{job_id}"}


@router.post("/api/v1/process/sync", dependencies=[Depends(_authorize)])
async def process_sync(
    request: Request,
    image: UploadFile = File(...),
    fmt: str | None = Form(None),
    format: str | None = Form(None),
    domain: str | None = Form(None),
    alto_profile: str | None = Form(None),
    dpi: int | None = Form(None),
    page_width_mm: float | None = Form(None),
    agency: str | None = Form(None),
    lang: str | None = Form(None),
    source_identifier: str | None = Form(None),
    physical_img_nr: int | None = Form(None),
):
    settings = _settings(request)
    selected_format = _validate_fmt(fmt or format)
    if selected_format == "multi":
        selected_format = "alto"
    _validate_domain(domain)
    options = _metadata(alto_profile, dpi, page_width_mm, agency, lang, source_identifier,
                        physical_img_nr, settings)
    filename, decoded, image_dpi = await _upload_image(
        image, settings, request.app.state.upload_executor)
    options["image_dpi"] = image_dpi
    try:
        future = request.app.state.jobs.submit_sync(decoded, filename, options)
    except QueueFullError as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "5"}) from exc
    try:
        while not future.done():
            await asyncio.sleep(0.01)
        result = future.result()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc) or type(exc).__name__) from exc
    return _formatted_response(result, selected_format)


def _job(request: Request, job_id: str) -> dict:
    job = request.app.state.jobs.status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/api/v1/status/{job_id}", dependencies=[Depends(_authorize)])
async def get_status(job_id: str, request: Request):
    job = _job(request, job_id)
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
        "mean_conf": job["mean_conf"],
        "n_lines": job["n_lines"],
        "error": job["error"],
    }


@router.get("/status/{job_id}", dependencies=[Depends(_authorize)])
async def status_legacy(job_id: str, request: Request):
    job = _job(request, job_id)
    return {
        "id": job["job_id"],
        "state": "success" if job["status"] == "done" else job["status"],
        "mean_conf": job["mean_conf"],
        "n_lines": job["n_lines"],
        "error": job["error"] or "",
    }


@router.get("/api/v1/jobs/{job_id}", dependencies=[Depends(_authorize)])
async def job_status(job_id: str, request: Request):
    return _job(request, job_id)


def _result_response(request: Request, job_id: str, which: str | None) -> Response:
    selected = _validate_which(which)
    state, value, fmt = request.app.state.jobs.output(job_id, selected)
    if state == "missing":
        raise HTTPException(status_code=404, detail="Job not found")
    if state in ("queued", "running"):
        raise HTTPException(status_code=202, detail=f"Job status: {state}")
    if state == "failed":
        status = 422 if "decode" in (value or "").lower() else 500
        raise HTTPException(status_code=status, detail=value or "Processing failed")
    return Response(content=value, media_type=MEDIA_TYPES[fmt])


@router.get("/api/v1/result/{job_id}", dependencies=[Depends(_authorize)])
async def get_result(job_id: str, request: Request, which: str | None = None):
    return _result_response(request, job_id, which)


@router.get("/download/{job_id}", dependencies=[Depends(_authorize)])
async def download_legacy(job_id: str, request: Request, which: str | None = None):
    return _result_response(request, job_id, which)


@router.get("/api/v1/jobs/{job_id}/result", dependencies=[Depends(_authorize)])
async def job_result(job_id: str, request: Request, format: str | None = None,
                     which: str | None = None):
    return _result_response(request, job_id, which or format)
