from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ArrayBackend:
    xp: object
    name: str
    device_id: int = 0
    stream: object = None
    detector_stream: object = None
    recognizer_stream: object = None

    @property
    def is_cuda(self) -> bool:
        return self.name == "cupy"

    def asnumpy(self, value, out=None):
        if self.is_cuda:
            return self.xp.asnumpy(value, out=out, stream=self.stream, blocking=True)
        source = np.asarray(value)
        if out is None:
            return source
        np.copyto(out, source, casting="no")
        return out

    def synchronize(self) -> None:
        if self.is_cuda:
            self.stream.synchronize()


def _cupy_with_device():
    try:
        cp = importlib.import_module("cupy")
        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp
    except Exception:
        return None
    return None


def _preload_cuda_libraries() -> None:
    
    
    try:
        ort = importlib.import_module("onnxruntime")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass


_TENSORRT_LIBRARY_HANDLES = []


def preload_tensorrt_libraries() -> None:
    if _TENSORRT_LIBRARY_HANDLES:
        return
    import ctypes

    ort = importlib.import_module("onnxruntime")
    library_dir = Path(ort.__file__).resolve().parent.parent / "tensorrt_libs"
    for name in ("libnvinfer.so.10", "libnvonnxparser.so.10",
                 "libnvinfer_plugin.so.10"):
        path = library_dir / name
        if not path.is_file():
            raise RuntimeError(f"TensorRT runtime library is missing: {path}")
        _TENSORRT_LIBRARY_HANDLES.append(
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL))


def select_backend(kind: str = "auto", device_id: int = 0,
                   blocking_sync: bool | None = None) -> ArrayBackend:
    if kind not in {"auto", "numpy", "cupy"}:
        raise ValueError(f"unknown array backend {kind!r}")
    cp = _cupy_with_device() if kind != "numpy" else None
    if cp is not None:
        use_blocking_sync = (os.environ.get("MICROTUZKA_GPU_BLOCKING_SYNC") == "1"
                             if blocking_sync is None else bool(blocking_sync))
        if use_blocking_sync:
            
            import ctypes
            driver = ctypes.CDLL("libcuda.so.1")
            handle = ctypes.c_int()
            if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(handle), int(device_id))
                    or driver.cuDevicePrimaryCtxSetFlags_v2(handle, 4)):
                raise RuntimeError("cuDevicePrimaryCtxSetFlags(BLOCKING_SYNC) failed")
        cp.cuda.Device(device_id).use()
        _preload_cuda_libraries()
        return ArrayBackend(cp, "cupy", int(device_id), cp.cuda.Stream(non_blocking=True),
                            cp.cuda.Stream(non_blocking=True),
                            cp.cuda.Stream(non_blocking=True))
    if kind == "cupy":
        raise RuntimeError("CuPy was requested but no CUDA device is available")
    return ArrayBackend(np, "numpy", int(device_id))


def is_cupy_array(value) -> bool:
    return type(value).__module__.split(".", 1)[0] == "cupy"


def asnumpy(value):
    if is_cupy_array(value):
        return importlib.import_module("cupy").asnumpy(value)
    return np.asarray(value)


_ORT_DTYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
               "tensor(int64)": np.int64, "tensor(int32)": np.int32,
               "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_}


def ortvalue_to_cupy(value, cp):
    if hasattr(value, "to_dlpack"):
        return cp.from_dlpack(value.to_dlpack())
    if hasattr(value, "__dlpack__"):
        return cp.from_dlpack(value)
    dtype = np.dtype(_ORT_DTYPES[value.data_type()])
    shape = tuple(int(dim) for dim in value.shape())
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    memory = cp.cuda.UnownedMemory(int(value.data_ptr()), nbytes, value)
    return cp.ndarray(shape, dtype=dtype, memptr=cp.cuda.MemoryPointer(memory, 0))
