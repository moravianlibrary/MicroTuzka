from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import threading
import time
import numpy as np
import onnxruntime as ort
from .backend import ArrayBackend, ortvalue_to_cupy, is_cupy_array
from .ort_provider import provider_chain
from .shared import SharedArrayPool
_CUPY_SIGMOID_KERNEL = None
_CUPY_SIGMOID_LOCK = threading.Lock()

def _sigmoid_inplace(channel, xp):
    global _CUPY_SIGMOID_KERNEL
    if _CUPY_SIGMOID_KERNEL is None:
        with _CUPY_SIGMOID_LOCK:
            if _CUPY_SIGMOID_KERNEL is None:
                _CUPY_SIGMOID_KERNEL = xp.ElementwiseKernel('float32 value', 'float32 output', 'output = 1.0f / (1.0f + expf(-fminf(fmaxf(value, -80.0f), 80.0f)));', 'microtuzka_sigmoid_inplace')
    _CUPY_SIGMOID_KERNEL(channel, channel)

@dataclass
class DetectorMaps:
    maps: np.ndarray
    gray: np.ndarray
    encoding: str = 'float32'
    owners: tuple = ()
    transfer_event: object = None

    @property
    def nbytes(self) -> int:
        return int(self.maps.nbytes + self.gray.nbytes)

    def decoded(self) -> np.ndarray:
        values = self.maps
        if values.ndim == 3 and values.shape[0] == 5 and (values.shape[-1] != 5):
            values = np.moveaxis(values, 0, 2)
            if self.gray is not None and self.gray.ndim == 2:
                values = values[:self.gray.shape[0], :self.gray.shape[1], :]
        if self.encoding != 'float32':
            raise ValueError(f'unknown detector-map encoding {self.encoding!r}')
        return np.asarray(values, dtype=np.float32)

def _ceil32(value: int) -> int:
    return (int(value) + 31) // 32 * 32

class GpuDetector:

    def __init__(self, model_path: str | Path, backend: ArrayBackend, provider: str='tensorrt', threads: int=1, precision: str='fp32', trt_cache_dir: str | Path | None=None, gpu_mem_limit: int=4 * 1024 ** 3, trt_workspace_bytes: int=1024 * 1024 ** 2):
        self.model_path = Path(model_path)
        self.backend = backend
        if provider not in {'cuda', 'tensorrt'}:
            raise ValueError(f'unknown ONNX Runtime provider {provider!r}')
        available = ort.get_available_providers()
        use_cuda = provider == 'cuda'
        use_trt = provider == 'tensorrt'
        if use_cuda and 'CUDAExecutionProvider' not in available:
            raise RuntimeError('CUDAExecutionProvider is not available')
        if use_trt and 'TensorrtExecutionProvider' not in available:
            raise RuntimeError('TensorrtExecutionProvider is not available')
        if use_cuda and (not backend.is_cuda):
            raise RuntimeError('CUDAExecutionProvider requires a live CuPy device')
        if use_trt and (not backend.is_cuda):
            raise RuntimeError('TensorrtExecutionProvider requires a live CuPy device')
        self.provider = 'TensorrtExecutionProvider' if use_trt else 'CUDAExecutionProvider' if use_cuda else 'CPUExecutionProvider'
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        options.log_verbosity_level = 0
        ort.set_default_logger_severity(3)
        providers = provider_chain('tensorrt' if use_trt else 'cuda' if use_cuda else 'cpu', backend, 'detector', precision, trt_cache_dir, gpu_mem_limit, trt_workspace_bytes)
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=providers)
        self.session_providers = tuple(self.session.get_providers())
        if use_trt and 'TensorrtExecutionProvider' not in self.session_providers:
            raise RuntimeError('TensorRT detector session did not activate TensorRT')
        if use_cuda and 'CUDAExecutionProvider' not in self.session_providers:
            raise RuntimeError('CUDA detector session did not activate CUDA')
        self.provider = 'tensorrt' if 'TensorrtExecutionProvider' in self.session_providers else 'cuda' if 'CUDAExecutionProvider' in self.session_providers else 'cpu'
        image_input = self.session.get_inputs()[0]
        self.input_name = image_input.name
        self.input_np_dtype = {'tensor(float)': np.float32, 'tensor(float16)': np.float16}.get(image_input.type)
        if self.input_np_dtype is None:
            raise TypeError(f'unsupported detector image input type {image_input.type!r}')
        self.input_xp_dtype = backend.xp.float16 if self.input_np_dtype == np.float16 else backend.xp.float32
        self.output_name = self.session.get_outputs()[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.contract = metadata.get('det_contract', 'maps')
        if self.contract != 'core':
            raise ValueError(f'Job U decoder requires the core contract, got {self.contract!r}')
        self.target_line_height = float(metadata.get('target_line_height_px', 12.0))
        self.stride = int(metadata.get('prediction_stride', metadata.get('output_stride', 4)))
        if self.stride < 1:
            raise ValueError(f'invalid detector prediction stride {self.stride}')

    def _input_batch(self, gray_images):
        xp = self.backend.xp
        images = [xp.asarray(image, dtype=xp.uint8) for image in gray_images]
        if any((image.ndim != 2 for image in images)):
            raise ValueError('detector inputs must be grayscale [H,W] pages')
        sizes = [(int(image.shape[0]), int(image.shape[1])) for image in images]
        height = _ceil32(max((h for h, _ in sizes)))
        width = _ceil32(max((w for _, w in sizes)))
        batch = xp.empty((len(images), 3, height, width), dtype=xp.float32)
        for index, image in enumerate(images):
            image_height, image_width = image.shape
            plane = batch[index, 0]
            xp.divide(image, xp.float32(255.0), out=plane[:image_height, :image_width])
            if image_width < width:
                plane[:image_height, image_width:] = plane[:image_height, image_width - 1:image_width]
            if image_height < height:
                plane[image_height:, :] = plane[image_height - 1:image_height, :]
            batch[index, 1] = plane
            batch[index, 2] = plane
        return (batch, sizes)

    def _run(self, batch):
        if self.provider in {'cpu', 'CPUExecutionProvider'}:
            return self.session.run([self.output_name], {self.input_name: self.backend.asnumpy(batch).astype(self.input_np_dtype, copy=False)})[0]
        import cupy as cp
        value = cp.ascontiguousarray(batch, dtype=self.input_xp_dtype)
        binding = self.session.io_binding()
        binding.bind_input(self.input_name, 'cuda', self.backend.device_id, self.input_np_dtype, value.shape, int(value.data.ptr))
        binding.bind_output(self.output_name, 'cuda', self.backend.device_id)
        with self.backend.detector_stream:
            self.session.run_with_iobinding(binding)
        return ortvalue_to_cupy(binding.get_outputs()[0], cp)

    @staticmethod
    def _decode_raw(raw, height: int, width: int):
        xp = __import__('cupy') if is_cupy_array(raw) else np
        maps = xp.asarray(raw[:5, :height, :width], dtype=xp.float32).transpose(1, 2, 0)
        maps = maps.copy()
        maps[:, :, 0] = 1.0 / (1.0 + xp.exp(-xp.clip(maps[:, :, 0], -80, 80)))
        maps[:, :, 4] = 1.0 / (1.0 + xp.exp(-xp.clip(maps[:, :, 4], -80, 80)))
        return maps

    @staticmethod
    def _decode_raw_nchw(raw):
        import cupy as cp
        maps = raw[:5]
        _sigmoid_inplace(maps[0], cp)
        _sigmoid_inplace(maps[4], cp)
        return maps

    def infer_batch(self, gray_images: list[object], shared_pool: SharedArrayPool | None=None, ready_event=None) -> list[DetectorMaps]:
        if not gray_images:
            return []
        if ready_event is not None and self.backend.is_cuda:
            self.backend.detector_stream.wait_event(ready_event)
        results = []
        shared_payloads = []
        for image in gray_images:
            stream_context = self.backend.detector_stream if self.backend.is_cuda else nullcontext()
            with stream_context:
                batch, sizes = self._input_batch([image])
                raw = self._run(batch)[0]
                height, width = sizes[0]
                if shared_pool is not None and np.dtype(raw.dtype) == np.dtype(np.float32):
                    maps = self._decode_raw_nchw(raw)
                else:
                    maps = self._decode_raw(raw, height, width)
                gray = self.backend.xp.asarray(image, dtype=self.backend.xp.uint8)
                if self.backend.is_cuda and shared_pool is None:
                    finished = self.backend.xp.cuda.Event(disable_timing=True)
                    finished.record(self.backend.detector_stream)
                    self.backend.stream.wait_event(finished)
                if shared_pool is not None:
                    maps_owner = shared_pool.allocate(maps.shape, maps.dtype)
                    gray_owner = shared_pool.allocate(gray.shape, gray.dtype)
                    maps_owner.copy_from_device_async(maps, self.backend.xp, self.backend.detector_stream)
                    gray_owner.copy_from_device_async(gray, self.backend.xp, self.backend.detector_stream)
                    payload = DetectorMaps(maps_owner.array, gray_owner.array, 'float32', (maps_owner, gray_owner))
                    shared_payloads.append(payload)
                else:
                    payload = DetectorMaps(self.backend.asnumpy(maps).astype(np.float32, copy=False), self.backend.asnumpy(gray), 'float32')
                results.append(payload)
        if shared_payloads:
            event = self.backend.xp.cuda.Event(disable_timing=True)
            event.record(self.backend.detector_stream)
            for payload in shared_payloads:
                payload.transfer_event = event
                for owner in payload.owners:
                    owner.set_pending_event(event)
        return results
