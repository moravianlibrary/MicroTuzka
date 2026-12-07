from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import os
import threading
import tempfile

import cv2
import numpy as np

from .config import Settings
from .pipeline import MicroTuzka


_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
             0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
_JPEG_STANDALONE = {0x01, *range(0xD0, 0xD9)}


def _jpeg_dimensions(content: bytes) -> tuple[int, int] | None:
    if not content.startswith(b"\xff\xd8"):
        return None
    position = 2
    while position + 4 <= len(content):
        if content[position] != 0xFF:
            return None
        while position < len(content) and content[position] == 0xFF:
            position += 1
        if position >= len(content):
            return None
        marker = content[position]
        position += 1
        if marker in (0xDA, 0xD9):
            return None
        if marker in _JPEG_STANDALONE:
            continue
        if position + 2 > len(content):
            return None
        segment_length = int.from_bytes(content[position:position + 2], "big")
        if segment_length < 2 or position + segment_length > len(content):
            return None
        if marker in _JPEG_SOF:
            payload = content[position + 2:position + segment_length]
            if len(payload) < 5:
                return None
            return int.from_bytes(payload[3:5], "big"), int.from_bytes(payload[1:3], "big")
        position += segment_length
    return None


def _tiff_dimensions(content: bytes) -> tuple[int, int] | None:
    if content[:2] == b"II":
        order = "little"
    elif content[:2] == b"MM":
        order = "big"
    else:
        return None
    if len(content) < 8 or int.from_bytes(content[2:4], order) != 42:
        return None
    ifd_offset = int.from_bytes(content[4:8], order)
    if ifd_offset + 2 > len(content):
        return None
    count = int.from_bytes(content[ifd_offset:ifd_offset + 2], order)
    end = min(len(content), ifd_offset + 2 + count * 12)
    dimensions = {}
    for offset in range(ifd_offset + 2, end - 11, 12):
        entry = content[offset:offset + 12]
        tag = int.from_bytes(entry[:2], order)
        kind = int.from_bytes(entry[2:4], order)
        values = int.from_bytes(entry[4:8], order)
        if tag not in (256, 257) or values < 1:
            continue
        if kind == 3:
            size = 2
        elif kind == 4:
            size = 4
        else:
            continue
        value_offset = (offset + 8 if values * size <= 4
                        else int.from_bytes(entry[8:12], order))
        if value_offset + size > len(content):
            continue
        dimensions[tag] = int.from_bytes(content[value_offset:value_offset + size], order)
    width, height = dimensions.get(256), dimensions.get(257)
    return (width, height) if width and height else None


def _jp2_boxes(content: bytes, start: int, end: int):
    position = start
    while position + 8 <= end:
        length = int.from_bytes(content[position:position + 4], "big")
        kind = content[position + 4:position + 8]
        header = 8
        if length == 1:
            if position + 16 > end:
                return
            length = int.from_bytes(content[position + 8:position + 16], "big")
            header = 16
        elif length == 0:
            length = end - position
        if length < header or position + length > end:
            return
        yield kind, position + header, position + length
        position += length


def _jp2_dimensions(content: bytes) -> tuple[int, int] | None:
    if content.startswith(b"\xffO"):
        marker = content.find(b"\xffQ", 2)
        if marker < 0 or marker + 38 > len(content):
            return None
        width = int.from_bytes(content[marker + 6:marker + 10], "big")
        height = int.from_bytes(content[marker + 10:marker + 14], "big")
        x_offset = int.from_bytes(content[marker + 14:marker + 18], "big")
        y_offset = int.from_bytes(content[marker + 18:marker + 22], "big")
        width, height = width - x_offset, height - y_offset
        return (width, height) if width > 0 and height > 0 else None
    for kind, start, end in _jp2_boxes(content, 0, len(content)):
        if kind != b"jp2h":
            continue
        for child, child_start, child_end in _jp2_boxes(content, start, end):
            if child == b"ihdr" and child_end - child_start >= 8:
                height = int.from_bytes(content[child_start:child_start + 4], "big")
                width = int.from_bytes(content[child_start + 4:child_start + 8], "big")
                return (width, height) if width and height else None
        return None
    return None


def image_kind(content: bytes) -> str | None:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if content.startswith(b"\xff\xd8"):
        return "jpg"
    if content[:4] in (b"II*\x00", b"MM\x00*"):
        return "tif"
    if content[4:8] == b"jP  " or content.startswith(b"\xffO\xffQ"):
        return "jp2"
    return None


def image_dimensions(content: bytes, filename: str = "") -> tuple[int, int] | None:
    kind = image_kind(content)
    if kind == "png":
        if len(content) >= 24 and content[12:16] == b"IHDR":
            width = int.from_bytes(content[16:20], "big")
            height = int.from_bytes(content[20:24], "big")
            return (width, height) if width and height else None
        return None
    if kind == "jpg":
        return _jpeg_dimensions(content)
    if kind == "tif":
        return _tiff_dimensions(content)
    if kind == "jp2":
        return _jp2_dimensions(content)
    return None


_WORKER_ENGINE: MicroTuzka | None = None


def _make_engine(settings: Settings) -> MicroTuzka:
    return MicroTuzka(
        settings.model_path(settings.detector_model),
        settings.model_path(settings.recognizer_model),
        settings.model_path(settings.vocab_model),
        threads=settings.threads,
        alto_dpi=settings.alto_dpi,
        alto_agency=settings.alto_agency,
        alto_language=settings.alto_language,
        alto_font_family=settings.alto_font_family,
        alto_page_width_mm=settings.alto_page_width_mm,
    )


def _worker_start(settings: Settings, shared_cores: bool) -> None:
    global _WORKER_ENGINE
    if shared_cores:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"
        cv2.setNumThreads(1)
    _WORKER_ENGINE = _make_engine(settings)


def _worker_ready() -> bool:
    return _WORKER_ENGINE is not None


def _worker_process(image, page_id: str | None, options: dict) -> dict:
    return _WORKER_ENGINE.process(image, page_id=page_id, **options)


class EnginePool:
    def __init__(self, settings: Settings, max_engines: int | None = None):
        self.settings = settings
        self.max_engines = max(1, int(max_engines or settings.workers))
        self.lock = threading.Lock()
        self.executor: ProcessPoolExecutor | None = None
        self.warmed = False

    def _pool(self) -> ProcessPoolExecutor:
        with self.lock:
            if self.executor is None:
                self.executor = ProcessPoolExecutor(
                    max_workers=self.max_engines,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_worker_start,
                    initargs=(self.settings, self.max_engines > 1))
            return self.executor

    def _discard(self, executor: ProcessPoolExecutor) -> None:
        with self.lock:
            if self.executor is executor:
                self.executor = None
        executor.shutdown(wait=False, cancel_futures=True)

    def _call(self, function, *args):
        executor = self._pool()
        try:
            return executor.submit(function, *args).result()
        except BrokenProcessPool as exc:
            self._discard(executor)
            raise RuntimeError("a CPU worker process exited unexpectedly") from exc

    def warm(self) -> None:
        if not self.warmed:
            self._call(_worker_ready)
            self.warmed = True

    def process(self, image, *, page_id: str | None = None, **options) -> dict:
        return self._call(_worker_process, image, page_id, options)

    def ready(self) -> bool:
        try:
            for filename in (self.settings.detector_model, self.settings.recognizer_model,
                             self.settings.vocab_model):
                self.settings.model_path(filename)
        except (FileNotFoundError, ValueError):
            return False
        return self.warmed

    def version_info(self) -> dict:
        return {
            "version": __import__("microtuzka").__version__,
            "detector_model": self.settings.detector_model,
            "recognizer_model": self.settings.recognizer_model,
        }

    def close(self) -> None:
        with self.lock:
            executor, self.executor = self.executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def build_runtime(settings: Settings, cpu_workers: int | None = None):
    if settings.device == "gpu":
        from microtuzka.gpu.runner import GpuRunner
        return GpuRunner(settings)
    return EnginePool(settings, max_engines=cpu_workers or settings.workers)


def _composite_alpha(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] not in (2, 4):
        return image
    if np.issubdtype(image.dtype, np.integer):
        maximum = np.iinfo(image.dtype).max
    else:
        maximum = 1.0 if image.size == 0 or float(np.nanmax(image)) <= 1.0 else 255.0
    color = image[:, :, :-1].astype(np.float64)
    alpha = image[:, :, -1:].astype(np.float64) / maximum
    output = color * alpha + maximum * (1.0 - alpha)
    return np.rint(np.clip(output, 0, maximum)).astype(image.dtype)


def decode_upload(content: bytes, filename: str, settings: Settings):
    _validate_upload(content, filename, settings)
    encoded = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("could not decode uploaded image")
    image = _composite_alpha(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 2:
        image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    if width * height > settings.max_image_pixels:
        raise OverflowError(f"image exceeds {settings.max_image_pixels} pixels")
    return image


def _validate_upload(content: bytes, filename: str, settings: Settings):
    if not content:
        raise ValueError("uploaded file is empty")
    if len(content) > settings.max_upload_bytes:
        raise OverflowError(f"upload exceeds {settings.max_upload_bytes} bytes")
    kind = image_kind(content)
    if kind is None:
        raise ValueError("unsupported image type; send a JPEG, PNG, TIFF or JPEG 2000 image")
    suffix = f".{kind}"
    dimensions = image_dimensions(content, filename)
    if dimensions is None:
        raise ValueError("could not read image dimensions from the file header")
    width, height = dimensions
    if width * height > settings.max_image_pixels:
        raise OverflowError(f"image exceeds {settings.max_image_pixels} pixels")
    return suffix, dimensions


def store_gpu_jpeg_upload(content: bytes, filename: str, settings: Settings):
    from pathlib import Path

    suffix, _ = _validate_upload(content, filename, settings)
    if suffix != ".jpg":
        raise ValueError("GPU file-backed upload requires a JPEG image")
    with tempfile.NamedTemporaryFile(prefix="microtuzka-", suffix=suffix,
                                     delete=False) as handle:
        handle.write(content)
        path = handle.name
    return Path(path)
