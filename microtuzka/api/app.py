from __future__ import annotations

from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from microtuzka import __version__
from microtuzka.config import Settings, settings_from_env
from microtuzka.runtime import build_runtime
from .jobs import JobManager
from .routes import router


UPLOAD_FORM_OVERHEAD_BYTES = 1_048_576


class UploadTooLargeError(Exception):
    pass


class UploadLimitMiddleware:
    def __init__(self, app, max_upload_bytes: int):
        self.app = app
        self.request_limit = max_upload_bytes + UPLOAD_FORM_OVERHEAD_BYTES

    async def __call__(self, scope, receive, send):
        watched = (scope["type"] == "http" and scope.get("method") == "POST"
                   and scope.get("path") in {"/api/v1/jobs", "/api/v1/process",
                                              "/api/v1/process/sync", "/upload"})
        if not watched:
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        raw_length = headers.get(b"content-length")
        if raw_length is not None:
            try:
                if int(raw_length) > self.request_limit:
                    await self._reject(send)
                    return
            except ValueError:
                pass
        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > self.request_limit:
                    raise UploadTooLargeError
            return message

        await self.app(scope, limited_receive, send)

    async def _reject(self, send):
        body = b'{"detail":"request body exceeds the configured upload limit"}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": body})


def create_app(settings: Settings | None = None) -> FastAPI:
    selected = settings or settings_from_env()
    runtime = build_runtime(selected)
    jobs = JobManager(runtime, selected, selected.result_ttl_seconds)
    upload_executor = ThreadPoolExecutor(
        max_workers=max(1, runtime.owners if selected.device == "gpu"
                        else selected.workers),
        thread_name_prefix="microtuzka-api-decode")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            if selected.device == "gpu":
                import cv2
                cv2.setNumThreads(selected.gpu_opencv_threads)
            runtime.warm()
            app.state.startup_error = None
        except Exception as exc:
            app.state.startup_error = str(exc) or type(exc).__name__
        yield
        jobs.close()
        close = getattr(runtime, "close", None)
        if close is not None:
            close()
        upload_executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title="MicroTuzka API", version=__version__, lifespan=lifespan)
    app.state.settings = selected
    app.state.runtime = runtime
    app.state.jobs = jobs
    app.state.upload_executor = upload_executor
    app.state.startup_error = None

    @app.exception_handler(UploadTooLargeError)
    async def upload_too_large(_request: Request, _exc: UploadTooLargeError):
        return JSONResponse({"detail": "request body exceeds the configured upload limit"},
                            status_code=413)

    app.add_middleware(UploadLimitMiddleware, max_upload_bytes=selected.max_upload_bytes)
    app.include_router(router)
    return app
