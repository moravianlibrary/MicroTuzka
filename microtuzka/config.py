from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent / "models"


def _integer(name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    try:
        value = default if raw is None else int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"{minimum}..{maximum}" if maximum is not None else f">={minimum}"
        raise ValueError(f"{name} must be {bound}")
    return value


def _nonnegative_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        value = default if raw is None else float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >=0")
    return value


def _boolean(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


def _choice(name: str, default: str, allowed: set[str]) -> str:
    value = os.environ.get(name, default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(sorted(allowed))}")
    return value


@dataclass(frozen=True)
class Settings:
    model_dir: Path = MODEL_DIR
    detector_model: str = "dec-crayon-v1.onnx"
    recognizer_model: str = "rec-chalk-v1.onnx"
    vocab_model: str = "vocab.json"
    threads: int = 1
    workers: int = 2
    queue_size: int = 8
    result_ttl_seconds: int = 3600
    max_retained_jobs: int = 1000
    max_upload_bytes: int = 40_000_000
    max_image_pixels: int = 100_000_000
    api_key: str | None = None
    alto_dpi: int = 0
    alto_agency: str = ""
    alto_language: str = "ces"
    alto_font_family: str = "Unknown"
    alto_page_width_mm: float = 0.0
    device: str = "cpu"
    gpu_recognizer_model: str = "rec-chalk-v1.fp32.onnx"
    gpu_owners: int = 0
    gpu_workers_per_owner: int = 0
    gpu_batch_pages: int = 2
    gpu_in_flight: int = 10
    gpu_memory_budget_mib: int = 0
    gpu_memory_limit_mib: int = 0
    gpu_trt_workspace_mib: int = 1024
    gpu_opencv_threads: int = 1
    gpu_threads: int = 1
    gpu_blocking_sync: bool = True
    gpu_provider: str = "tensorrt"
    gpu_detector_precision: str = "fp32"
    gpu_recognizer_precision: str = "fp16"
    gpu_trt_cache_dir: Path = Path.home() / ".cache" / "microtuzka" / "trt"
    gpu_startup_timeout_seconds: int = 7200
    gpu_job_timeout_seconds: int = 3600

    def model_path(self, filename: str) -> Path:
        name = Path(filename)
        if name.name != filename:
            raise ValueError(f"model must be a filename under {self.model_dir}, got {filename!r}")
        path = self.model_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"model file not found: {path}")
        return path


def settings_from_env(device_override: str | None = None) -> Settings:
    env_path = Path.cwd() / "microtuzka.env"
    if not env_path.is_file():
        env_path = ROOT / "microtuzka.env"
    load_dotenv(env_path, override=False)
    model_dir = Path(os.environ.get("MICROTUZKA_MODEL_DIR") or MODEL_DIR).expanduser()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
    device = (_choice("MICROTUZKA_DEVICE", "cpu", {"cpu", "gpu"})
              if device_override is None else device_override)
    if device not in {"cpu", "gpu"}:
        raise ValueError("MICROTUZKA_DEVICE must be one of cpu, gpu")
    gpu_enabled = device == "gpu"

    def gpu_integer(name: str, default: int, minimum: int,
                    maximum: int | None = None) -> int:
        return (_integer(name, default, minimum, maximum) if gpu_enabled
                else default)

    def gpu_boolean(name: str, default: bool) -> bool:
        return _boolean(name, default) if gpu_enabled else default

    def gpu_choice(name: str, default: str, allowed: set[str]) -> str:
        return _choice(name, default, allowed) if gpu_enabled else default

    gpu_cache_dir = (Path(os.environ.get("MICROTUZKA_TRT_CACHE_DIR") or
                          cache_home / "microtuzka" / "trt").expanduser()
                     if gpu_enabled else cache_home / "microtuzka" / "trt")
    return Settings(
        model_dir=model_dir,
        detector_model=os.environ.get("MICROTUZKA_DETECTOR_MODEL", "dec-crayon-v1.onnx"),
        recognizer_model=os.environ.get("MICROTUZKA_RECOGNIZER_MODEL", "rec-chalk-v1.onnx"),
        vocab_model=os.environ.get("MICROTUZKA_VOCAB_MODEL", "vocab.json"),
        threads=_integer("MICROTUZKA_THREADS", 1, 1, 64),
        workers=_integer("MICROTUZKA_WORKERS", 2, 1, 64),
        queue_size=_integer("MICROTUZKA_QUEUE_SIZE", 8, 0, 10000),
        result_ttl_seconds=_integer("MICROTUZKA_RESULT_TTL_SECONDS", 3600, 60, 604800),
        max_retained_jobs=_integer("MICROTUZKA_MAX_RETAINED_JOBS", 1000, 1, 1000000),
        max_upload_bytes=_integer("MICROTUZKA_MAX_UPLOAD_BYTES", 40_000_000, 1),
        max_image_pixels=_integer("MICROTUZKA_MAX_IMAGE_PIXELS", 100_000_000, 1),
        api_key=os.environ.get("MICROTUZKA_API_KEY") or None,
        alto_dpi=_integer("MICROTUZKA_ALTO_DPI", 0, 0, 2400),
        alto_page_width_mm=_nonnegative_float("MICROTUZKA_ALTO_PAGE_WIDTH_MM", 0.0),
        alto_agency=os.environ.get("MICROTUZKA_ALTO_AGENCY", ""),
        alto_language=os.environ.get("MICROTUZKA_ALTO_LANG", "ces"),
        alto_font_family=os.environ.get("MICROTUZKA_ALTO_FONTFAMILY", "Unknown"),
        device=device,
        gpu_recognizer_model=(os.environ.get("MICROTUZKA_GPU_RECOGNIZER_MODEL",
                                             "rec-chalk-v1.fp32.onnx")
                              if gpu_enabled else "rec-chalk-v1.fp32.onnx"),
        gpu_owners=gpu_integer("MICROTUZKA_GPU_OWNERS", 0, 0, 64),
        gpu_workers_per_owner=gpu_integer("MICROTUZKA_GPU_WORKERS_PER_OWNER", 0, 0, 32),
        gpu_batch_pages=gpu_integer("MICROTUZKA_GPU_BATCH_PAGES", 2, 1, 64),
        gpu_in_flight=gpu_integer("MICROTUZKA_GPU_IN_FLIGHT", 10, 1, 128),
        gpu_memory_budget_mib=gpu_integer("MICROTUZKA_GPU_MEMORY_BUDGET_MIB", 0, 0),
        gpu_memory_limit_mib=gpu_integer("MICROTUZKA_GPU_MEMORY_LIMIT_MIB", 0, 0),
        gpu_trt_workspace_mib=gpu_integer("MICROTUZKA_GPU_TRT_WORKSPACE_MIB", 1024, 64),
        gpu_opencv_threads=gpu_integer("MICROTUZKA_GPU_OPENCV_THREADS", 1, 0, 64),
        gpu_threads=gpu_integer("MICROTUZKA_GPU_THREADS", 1, 1, 64),
        gpu_blocking_sync=gpu_boolean("MICROTUZKA_GPU_BLOCKING_SYNC", True),
        gpu_provider=gpu_choice("MICROTUZKA_GPU_PROVIDER", "tensorrt",
                                {"tensorrt", "cuda"}),
        gpu_detector_precision=gpu_choice("MICROTUZKA_GPU_DETECTOR_PRECISION", "fp32",
                                          {"fp32", "fp16"}),
        gpu_recognizer_precision=gpu_choice("MICROTUZKA_GPU_REC_PRECISION", "fp16",
                                            {"fp32", "fp16"}),
        gpu_trt_cache_dir=gpu_cache_dir,
        gpu_startup_timeout_seconds=gpu_integer(
            "MICROTUZKA_GPU_STARTUP_TIMEOUT_SECONDS", 7200, 1),
        gpu_job_timeout_seconds=gpu_integer("MICROTUZKA_GPU_JOB_TIMEOUT_SECONDS",
                                             3600, 1),
    )
