from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
import time

from microtuzka import __version__
from microtuzka.alto import validate_language
from microtuzka.config import settings_from_env
from microtuzka.formats import formatted_result
from microtuzka.runtime import build_runtime


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".jp2"}
FORMATS = {"alto", "txt", "page"}
SUFFIXES = {"alto": ".alto.xml", "txt": ".txt", "page": ".page.xml"}


def _cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, remainder = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{remainder:02d}s"
    hours, remainder = divmod(minutes, 60)
    return f"{hours}h{remainder:02d}m"


def _formats(value: str) -> tuple[str, ...]:
    formats = tuple(dict.fromkeys(item.strip().lower() for item in value.split(",")
                                   if item.strip()))
    invalid = sorted(set(formats) - FORMATS)
    if invalid or not formats:
        raise argparse.ArgumentTypeError(
            f"format must be a comma-separated selection of alto, txt, page; invalid: {', '.join(invalid)}")
    return formats


def _language(value: str) -> str:
    try:
        return validate_language(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _validate_gpu_settings(settings) -> None:
    bounds = {
        "GPU owners": (settings.gpu_owners, 0, 64),
        "GPU workers per owner": (settings.gpu_workers_per_owner, 0, 32),
        "GPU batch pages": (settings.gpu_batch_pages, 1, 64),
        "GPU in-flight": (settings.gpu_in_flight, 1, 128),
        "GPU memory budget MiB": (settings.gpu_memory_budget_mib, 0, None),
        "GPU memory limit MiB": (settings.gpu_memory_limit_mib, 0, None),
        "GPU TensorRT workspace MiB": (settings.gpu_trt_workspace_mib, 64, None),
        "GPU OpenCV threads": (settings.gpu_opencv_threads, 0, 64),
        "GPU ONNX threads": (settings.gpu_threads, 1, 64),
    }
    for name, (value, minimum, maximum) in bounds.items():
        if value < minimum or (maximum is not None and value > maximum):
            limit = f"{minimum}..{maximum}" if maximum is not None else f">={minimum}"
            raise ValueError(f"{name} must be {limit}")


def _check_output_collisions(images: list[tuple[Path, Path]], output_dir: Path,
                             selected_formats: tuple[str, ...]) -> None:
    targets: dict[Path, Path] = {}
    for image_path, relative_path in images:
        for selected_format in selected_formats:
            suffix = SUFFIXES[selected_format]
            target = ((output_dir / relative_path).with_suffix(suffix)).resolve()
            previous = targets.get(target)
            if previous is not None:
                raise ValueError(
                    f"output collision: {previous} and {image_path} both write {target}")
            targets[target] = image_path


def _images(input_path: Path) -> list[tuple[Path, Path]]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"unsupported image type: {input_path.suffix or '(no extension)'}")
        return [(input_path, Path(input_path.name))]
    if not input_path.is_dir():
        raise FileNotFoundError(f"input path does not exist: {input_path}")
    return [(path, path.relative_to(input_path))
            for path in sorted(input_path.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microtuzka",
        description="OCR for standard printed documents",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", nargs="?", type=Path,
                        help="image file or folder of images")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--format", type=_formats, default=_formats("alto,txt"),
                        help="comma-separated output formats")
    parser.add_argument("--workers", type=int, default=_cpu_count(),
                        help="independent page workers; each worker owns one ONNX engine")
    parser.add_argument("--device", choices=("cpu", "gpu"), default=None)
    parser.add_argument("--gpu-owners", type=int, default=None)
    parser.add_argument("--gpu-workers-per-owner", type=int, default=None)
    parser.add_argument("--gpu-batch-pages", type=int, default=None)
    parser.add_argument("--gpu-in-flight", type=int, default=None)
    parser.add_argument("--gpu-memory-budget-mib", type=int, default=None)
    parser.add_argument("--gpu-memory-limit-mib", type=int, default=None)
    parser.add_argument("--gpu-trt-workspace-mib", type=int, default=None)
    parser.add_argument("--gpu-opencv-threads", type=int, default=None)
    parser.add_argument("--gpu-threads", type=int, default=None)
    parser.add_argument("--gpu-provider", choices=("tensorrt", "cuda"), default=None)
    parser.add_argument("--gpu-detector-precision", choices=("fp32", "fp16"), default=None)
    parser.add_argument("--gpu-recognizer-precision", choices=("fp32", "fp16"), default=None)
    parser.add_argument("--gpu-recognizer-model", default=None)
    parser.add_argument("--gpu-trt-cache-dir", type=Path, default=None)
    parser.add_argument("--gpu-blocking-sync", action=argparse.BooleanOptionalAction,
                        default=None)
    parser.add_argument("--threads", type=int, default=None,
                        help="ONNX Runtime threads per page worker; defaults to MICROTUZKA_THREADS")
    parser.add_argument("--alto-profile", choices=("ndk", "basic"), default="ndk")
    parser.add_argument("--dpi", type=int, default=None,
                        help="ALTO scan resolution; 0 reads image metadata, then page width")
    parser.add_argument("--page-width-mm", type=float, default=None,
                        help="Physical page width used when the image has no DPI metadata")
    parser.add_argument("--agency", default=None,
                        help="ALTO processing agency; defaults to MICROTUZKA_ALTO_AGENCY")
    parser.add_argument("--lang", type=_language, default=None,
                        help="ALTO language code; defaults to MICROTUZKA_ALTO_LANG")
    parser.add_argument("--font-family", default=None,
                        help="ALTO font-family value; defaults to MICROTUZKA_ALTO_FONTFAMILY")
    parser.add_argument("--source-identifier", default=None)
    parser.add_argument("--physical-img-nr", type=int, default=None)
    parser.add_argument("--detector-model", default=None,
                        help="detector model filename under the configured model directory")
    parser.add_argument("--recognizer-model", default=None,
                        help="recognizer model filename under the configured model directory")
    parser.add_argument("--version", action="version", version=f"microtuzka {__version__}")
    return parser


def _write_outputs(result: dict, relative_path: Path, output_dir: Path,
                   selected_formats: tuple[str, ...]) -> None:
    for selected_format in selected_formats:
        suffix = SUFFIXES[selected_format]
        target = (output_dir / relative_path).with_suffix(suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(formatted_result(result, selected_format), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.input is None:
        parser.error("input image or folder is required")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.dpi is not None and not 0 <= args.dpi <= 2400:
        parser.error("--dpi must be between 0 and 2400")
    if (args.page_width_mm is not None
            and (not math.isfinite(args.page_width_mm) or args.page_width_mm < 0)):
        parser.error("--page-width-mm must be a finite number >= 0")
    if args.physical_img_nr is not None and args.physical_img_nr < 1:
        parser.error("--physical-img-nr must be positive")
    try:
        images = _images(args.input)
        if not images:
            raise ValueError(f"no supported images found in {args.input}")
        configured = settings_from_env(device_override=args.device)
        settings = replace(
            configured,
            device=configured.device if args.device is None else args.device,
            detector_model=args.detector_model or configured.detector_model,
            recognizer_model=args.recognizer_model or configured.recognizer_model,
            threads=configured.threads if args.threads is None else args.threads,
            gpu_owners=configured.gpu_owners if args.gpu_owners is None else args.gpu_owners,
            gpu_workers_per_owner=(configured.gpu_workers_per_owner
                                   if args.gpu_workers_per_owner is None
                                   else args.gpu_workers_per_owner),
            gpu_batch_pages=(configured.gpu_batch_pages if args.gpu_batch_pages is None
                             else args.gpu_batch_pages),
            gpu_in_flight=(configured.gpu_in_flight if args.gpu_in_flight is None
                           else args.gpu_in_flight),
            gpu_memory_budget_mib=(configured.gpu_memory_budget_mib
                                   if args.gpu_memory_budget_mib is None
                                   else args.gpu_memory_budget_mib),
            gpu_memory_limit_mib=(configured.gpu_memory_limit_mib
                                  if args.gpu_memory_limit_mib is None
                                  else args.gpu_memory_limit_mib),
            gpu_trt_workspace_mib=(configured.gpu_trt_workspace_mib
                                   if args.gpu_trt_workspace_mib is None
                                   else args.gpu_trt_workspace_mib),
            gpu_opencv_threads=(configured.gpu_opencv_threads
                                if args.gpu_opencv_threads is None
                                else args.gpu_opencv_threads),
            gpu_threads=(configured.gpu_threads if args.gpu_threads is None
                         else args.gpu_threads),
            gpu_provider=configured.gpu_provider if args.gpu_provider is None
                         else args.gpu_provider,
            gpu_detector_precision=(configured.gpu_detector_precision
                                    if args.gpu_detector_precision is None
                                    else args.gpu_detector_precision),
            gpu_recognizer_precision=(configured.gpu_recognizer_precision
                                      if args.gpu_recognizer_precision is None
                                      else args.gpu_recognizer_precision),
            gpu_recognizer_model=(configured.gpu_recognizer_model
                                  if args.gpu_recognizer_model is None
                                  else args.gpu_recognizer_model),
            gpu_trt_cache_dir=(configured.gpu_trt_cache_dir
                               if args.gpu_trt_cache_dir is None
                               else args.gpu_trt_cache_dir),
            gpu_blocking_sync=(configured.gpu_blocking_sync
                               if args.gpu_blocking_sync is None
                               else args.gpu_blocking_sync),
        )
        if not 1 <= settings.threads <= 64:
            raise ValueError("--threads / MICROTUZKA_THREADS must be between 1 and 64")
        if settings.device == "gpu":
            _validate_gpu_settings(settings)
        validate_language(args.lang if args.lang is not None else settings.alto_language)
        recognizer_model = (settings.gpu_recognizer_model if settings.device == "gpu"
                            else settings.recognizer_model)
        for name in (settings.detector_model, recognizer_model, settings.vocab_model):
            settings.model_path(name)
        _check_output_collisions(images, args.out_dir, args.format)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    runtime = build_runtime(settings, cpu_workers=args.workers)
    if settings.device == "gpu":
        print(f"Starting GPU runtime with {runtime.owners} owner(s) and "
              f"{runtime.workers_per_owner} CPU worker(s) per owner", flush=True)
        try:
            runtime.warm()
        except Exception as exc:
            print(f"GPU startup ERROR: {str(exc) or type(exc).__name__}",
                  file=sys.stderr, flush=True)
            runtime.close()
            return 1
    output_dir = args.out_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "alto_profile": args.alto_profile,
        "alto_dpi": args.dpi if args.dpi is not None else settings.alto_dpi,
        "alto_page_width_mm": (args.page_width_mm if args.page_width_mm is not None
                               else settings.alto_page_width_mm),
        "alto_agency": args.agency if args.agency is not None else settings.alto_agency,
        "alto_language": args.lang if args.lang is not None else settings.alto_language,
        "alto_font_family": (args.font_family if args.font_family is not None
                             else settings.alto_font_family),
        "source_identifier": args.source_identifier,
        "physical_img_nr": args.physical_img_nr,
    }
    started = time.monotonic()
    failures = []
    total = len(images)
    if settings.device == "gpu":
        print(f"Processing {total} image(s) with {runtime.owners} GPU owner(s), "
              f"{runtime.workers_per_owner} CPU worker(s) per owner, "
              f"batch {settings.gpu_batch_pages}, in-flight {settings.gpu_in_flight}",
              flush=True)
    elif total > 1 or args.input.is_dir():
        print(f"Processing {total} image(s) with {args.workers} worker(s), "
              f"{settings.threads} ONNX thread(s) per worker", flush=True)
    executor = None
    try:
        if settings.device == "gpu":
            def submit(image_path):
                return runtime.submit(image_path, page_id=image_path.name, options=metadata)
        else:
            executor = ThreadPoolExecutor(max_workers=args.workers,
                                          thread_name_prefix="microtuzka-cli")

            def submit(image_path):
                return executor.submit(runtime.process, image_path,
                                       page_id=image_path.name, **metadata)
        futures = {submit(image_path): (image_path, relative_path)
                   for image_path, relative_path in images}
        for index, future in enumerate(as_completed(futures), 1):
            image_path, relative_path = futures[future]
            elapsed = time.monotonic() - started
            eta = elapsed / index * (total - index)
            try:
                result = future.result()
                _write_outputs(result, relative_path, output_dir, args.format)
                state = "written"
            except Exception as exc:
                failures.append((relative_path, str(exc) or type(exc).__name__))
                state = f"ERROR: {str(exc) or type(exc).__name__}"
            print(f"[{index}/{total}] {relative_path.as_posix()} {state} "
                  f"ETA {_duration(eta)}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        close = getattr(runtime, "close", None)
        if close is not None:
            close()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
