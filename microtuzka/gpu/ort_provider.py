from __future__ import annotations

import os
from pathlib import Path

from .backend import preload_tensorrt_libraries


def provider_chain(provider: str, backend, role: str, precision: str = "fp32",
                   cache_dir: str | Path | None = None,
                   gpu_mem_limit: int = 4 * 1024**3,
                   trt_workspace_bytes: int = 1024 * 1024**2):
    if provider == "cpu":
        return ["CPUExecutionProvider"]
    cuda_options = {
        "device_id": str(backend.device_id),
        "use_tf32": "0",
        "cudnn_conv_algo_search": "HEURISTIC",
        "arena_extend_strategy": "kSameAsRequested",
        "gpu_mem_limit": str(int(gpu_mem_limit)),
        "user_compute_stream": str(int(backend.detector_stream.ptr
                                         if role == "detector"
                                         else backend.recognizer_stream.ptr)),
    }
    if provider == "cuda":
        return [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
    if provider != "tensorrt":
        raise ValueError(f"unknown ONNX Runtime provider {provider!r}")
    if precision not in {"fp32", "fp16"}:
        raise ValueError(f"unknown TensorRT precision {precision!r}")
    if cache_dir is None:
        raise ValueError("TensorRT requires a cache directory")
    preload_tensorrt_libraries()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    if role == "detector":
        minimum = "image:1x3x128x128"
        optimum = "image:1x3x512x512"
        maximum = "image:1x3x4096x3200"
    elif role == "recognizer":
        
        
        
        minimum = "image:1x1x40x1,widths:1"
        optimum = "image:48x1x40x1024,widths:48"
        maximum = "image:64x1x40x3400,widths:64"
    else:
        raise ValueError(f"unknown TensorRT model role {role!r}")
    trt_options = {
        "device_id": str(backend.device_id),
        "user_compute_stream": cuda_options["user_compute_stream"],
        "trt_fp16_enable": "True" if precision == "fp16" else "False",
        "trt_engine_cache_enable": "True",
        "trt_engine_cache_path": str(cache_dir / "engine"),
        "trt_timing_cache_enable": "True",
        "trt_timing_cache_path": str(cache_dir / "timing.cache"),
        "trt_detailed_build_log": "False",
        "trt_profile_min_shapes": minimum,
        "trt_profile_opt_shapes": optimum,
        "trt_profile_max_shapes": maximum,
        "trt_max_workspace_size": str(int(trt_workspace_bytes)),
    }
    return [("TensorrtExecutionProvider", trt_options),
            ("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
