from __future__ import annotations
from pathlib import Path
import numpy as np
import onnxruntime as ort
from microtuzka.pipeline import TARGET_HEIGHT
from .backend import ArrayBackend, ortvalue_to_cupy
from .ctc import collapse_ids, decode_events
from .ort_provider import provider_chain
from .shared import SharedArrayOwner, SharedArrayPool
_SHARED_ARENAS: set[int] = set()

def _register_shared_cuda_arena(device_id: int):
    if device_id in _SHARED_ARENAS:
        return
    memory_info = ort.OrtMemoryInfo('Cuda', ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, int(device_id), ort.OrtMemType.DEFAULT)
    arena = ort.OrtArenaCfg({'arena_extend_strategy': 1})
    ort.create_and_register_allocator_v2('CUDAExecutionProvider', memory_info, {'device_id': str(device_id)}, arena)
    _SHARED_ARENAS.add(device_id)

class GpuRecognizer:

    def __init__(self, model_path: str | Path, vocab: list[str], backend: ArrayBackend, provider: str='tensorrt', threads: int=1, max_width: int=1600, max_lines: int=64, width_ratio: float=1.3, area_cap: int=2000000, shape_buckets: bool=True, precision: str='fp32', trt_cache_dir: str | Path | None=None, gpu_mem_limit: int=4 * 1024 ** 3, trt_workspace_bytes: int=1024 * 1024 ** 2):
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
        self.backend = backend
        self.provider = 'TensorrtExecutionProvider' if use_trt else 'CUDAExecutionProvider' if use_cuda else 'CPUExecutionProvider'
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        options.log_verbosity_level = 0
        ort.set_default_logger_severity(3)
        providers = provider_chain('tensorrt' if use_trt else 'cuda' if use_cuda else 'cpu', backend, 'recognizer', precision, trt_cache_dir, gpu_mem_limit, trt_workspace_bytes)
        if use_cuda and (not use_trt) and shape_buckets:
            _register_shared_cuda_arena(backend.device_id)
            options.add_session_config_entry('session.use_env_allocators', '1')
        self._model_path, self._options, self._providers = (str(model_path), options, providers)
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        self.session_providers = tuple(self.session.get_providers())
        if use_trt and 'TensorrtExecutionProvider' not in self.session_providers:
            raise RuntimeError('TensorRT recognizer session did not activate TensorRT')
        if use_cuda and 'CUDAExecutionProvider' not in self.session_providers:
            raise RuntimeError('CUDA recognizer session did not activate CUDA')
        self.provider = 'tensorrt' if 'TensorrtExecutionProvider' in self.session_providers else 'cuda' if 'CUDAExecutionProvider' in self.session_providers else 'cpu'
        inputs = self.session.get_inputs()
        self.image_input = inputs[0].name
        self.image_input_np_dtype = {'tensor(float)': np.float32, 'tensor(float16)': np.float16}.get(inputs[0].type)
        if self.image_input_np_dtype is None:
            raise TypeError(f'unsupported recognizer image input type {inputs[0].type!r}')
        self.image_input_xp_dtype = backend.xp.float16 if self.image_input_np_dtype == np.float16 else backend.xp.float32
        self.width_input = next((item.name for item in inputs if 'width' in item.name.lower()), None)
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.discrete_output_names = ('best_ids', 'best_prob', 'lengths')
        self.use_discrete_outputs = all((name in self.output_names for name in self.discrete_output_names))
        self.vocab = list(vocab)
        self.max_width = int(max_width)
        self.max_lines = int(max_lines)
        self.width_ratio = float(width_ratio)
        self.area_cap = int(area_cap)
        self.pad_multiple = 4 if self.width_input is not None else 1
        self.frame_stride = self._frame_stride()
        self.shape_buckets = bool(use_cuda and (not use_trt) and shape_buckets)
        self._sessions: dict[tuple[int, int], object] = {}
        self.width_buckets = self._width_buckets()
        if self.shape_buckets:
            self.warmup()

    def _width_buckets(self) -> list[int]:
        buckets, width = ([], 64)
        limit = (self.max_width + self.pad_multiple - 1) // self.pad_multiple * self.pad_multiple
        while width < limit:
            buckets.append(width)
            width *= 2
        buckets.append(limit)
        return buckets

    def _batch_buckets(self, width: int) -> tuple[int, int]:
        large = self.max_lines
        while large > 8 and large * width > 73728:
            large //= 2
        return (max(4, large // 4), large)

    def _session_for(self, shape: tuple[int, int]):
        if not self.shape_buckets:
            return self.session
        session = self._sessions.get(shape)
        if session is None:
            session = ort.InferenceSession(self._model_path, sess_options=self._options, providers=self._providers)
            self._sessions[shape] = session
        return session

    def warmup(self):
        xp = self.backend.xp
        if self.backend.is_cuda:
            with self.backend.recognizer_stream:
                for width in self.width_buckets:
                    for batch in self._batch_buckets(width):
                        images = xp.zeros((batch, 1, TARGET_HEIGHT, width), dtype=xp.float32)
                        self._run(images, np.full(batch, width, dtype=np.int64))
                self.backend.recognizer_stream.synchronize()
        else:
            for width in self.width_buckets:
                for batch in self._batch_buckets(width):
                    images = xp.zeros((batch, 1, TARGET_HEIGHT, width), dtype=xp.float32)
                    self._run(images, np.full(batch, width, dtype=np.int64))

    def _plan(self, widths: list[int]) -> list[tuple[list[int], int, int]]:
        if not self.shape_buckets:
            plan = []
            for group in self._groups(widths):
                max_w = max((widths[index] for index in group))
                plan.append((group, len(group), (max_w + self.pad_multiple - 1) // self.pad_multiple * self.pad_multiple))
            return plan
        by_bucket: dict[int, list[int]] = {}
        for index in sorted(range(len(widths)), key=lambda i: widths[i]):
            bucket = next((b for b in self.width_buckets if b >= widths[index]))
            by_bucket.setdefault(bucket, []).append(index)
        plan = []
        for bucket, indices in by_bucket.items():
            small, large = self._batch_buckets(bucket)
            for start in range(0, len(indices), large):
                group = indices[start:start + large]
                plan.append((group, small if len(group) <= small else large, bucket))
        return plan

    def _run(self, images, widths, output_names=None):
        session = self._session_for(tuple((int(v) for v in (images.shape[0], images.shape[3]))))
        selected_outputs = self.output_names if output_names is None else list(output_names)
        if self.provider in {'cpu', 'CPUExecutionProvider'}:
            feed = {self.image_input: self.backend.asnumpy(images).astype(self.image_input_np_dtype, copy=False)}
            if self.width_input is not None:
                feed[self.width_input] = np.asarray(widths, dtype=np.int64)
            outputs = session.run(selected_outputs, feed)
            return dict(zip(selected_outputs, outputs))
        import cupy as cp
        image_value = cp.ascontiguousarray(images, dtype=self.image_input_xp_dtype)
        width_value = cp.asarray(widths, dtype=cp.int64) if self.width_input is not None else None
        binding = session.io_binding()
        binding.bind_input(self.image_input, 'cuda', self.backend.device_id, self.image_input_np_dtype, image_value.shape, int(image_value.data.ptr))
        if width_value is not None:
            binding.bind_input(self.width_input, 'cuda', self.backend.device_id, np.int64, width_value.shape, int(width_value.data.ptr))
        for name in selected_outputs:
            binding.bind_output(name, 'cuda', self.backend.device_id)
        session.run_with_iobinding(binding)
        return {name: ortvalue_to_cupy(value, cp) for name, value in zip(selected_outputs, binding.get_outputs())}

    def _frame_stride(self) -> int:
        width = 128
        xp = self.backend.xp
        if self.backend.is_cuda:
            with self.backend.recognizer_stream:
                image = xp.zeros((1, 1, TARGET_HEIGHT, width), dtype=xp.float32)
                self.shape_buckets = False
                result = self._run(image, np.asarray([width], dtype=np.int64))
        else:
            image = xp.zeros((1, 1, TARGET_HEIGHT, width), dtype=xp.float32)
            self.shape_buckets = False
            result = self._run(image, np.asarray([width], dtype=np.int64))
        logits = result.get('logits')
        if logits is None:
            best = result.get('best_ids')
            if best is None or best.ndim != 2:
                raise ValueError('recognizer must return logits or frame ids')
            frames = int(best.shape[1])
        else:
            if logits.ndim != 3 or int(logits.shape[1]) <= 0:
                raise ValueError(f'recognizer logits must be [B,T,C], got {logits.shape}')
            frames = int(logits.shape[1])
        return max(1, int(round(width / frames)))

    def _pack(self, crops: list[object], group: list[int], widths: list[int], max_w: int, batch: int | None=None):
        xp = self.backend.xp
        packed = xp.zeros((batch or len(group), 1, TARGET_HEIGHT, max_w), dtype=xp.uint8)
        for row, index in enumerate(group):
            packed[row, 0, :, :widths[index]] = xp.asarray(crops[index])[:, :widths[index]]
        return packed.astype(xp.float32) / xp.float32(255.0)

    def _groups(self, widths: list[int]) -> list[list[int]]:
        ordered = sorted(range(len(widths)), key=lambda i: min(widths[i], self.max_width))
        groups, current = ([], [])
        min_w = max_w = 0
        for index in ordered:
            width = min(widths[index], self.max_width)
            next_min = width if not current else min(min_w, width)
            next_max = width if not current else max(max_w, width)
            too_wide = bool(current) and next_max > next_min * self.width_ratio
            too_many = len(current) >= self.max_lines
            too_large = bool(current) and (len(current) + 1) * TARGET_HEIGHT * next_max > self.area_cap
            if too_wide or too_many or too_large:
                groups.append(current)
                current = []
                min_w = max_w = 0
            current.append(index)
            min_w = width if len(current) == 1 else min(min_w, width)
            max_w = width if len(current) == 1 else max(max_w, width)
        if current:
            groups.append(current)
        return groups

    def _decode_ids(self, ids, probabilities, length: int, line_confidence: float | None=None, word_confidences: list[float] | None=None) -> dict:
        events, previous = ([], 0)
        for timestep in range(length):
            index = int(ids[timestep])
            if index and index != previous:
                probability = float(probabilities[timestep]) if probabilities is not None else 1.0
                events.append((self.vocab[index - 1], timestep, probability))
            previous = index
        text = ''.join((char for char, _, _ in events))
        confidence = float(line_confidence) if line_confidence is not None else float(np.mean([prob for _, _, prob in events])) if events else 0.0
        words, current = ([], [])
        for char, timestep, probability in events:
            if char == ' ':
                if current:
                    word_index = len(words)
                    words.append((''.join((item[0] for item in current)), current[0][1], timestep - 1, float(word_confidences[word_index]) if word_confidences is not None and word_index < len(word_confidences) else float(np.mean([item[2] for item in current]))))
                    current = []
            else:
                current.append((char, timestep, probability))
        if current:
            word_index = len(words)
            words.append((''.join((item[0] for item in current)), current[0][1], current[-1][1], float(word_confidences[word_index]) if word_confidences is not None and word_index < len(word_confidences) else float(np.mean([item[2] for item in current]))))
        return {'text': text, 'confidence': confidence, 'words': words}

    def run_events(self, crops: list[object], shared: bool=False, async_transfer: bool=False, shared_pool: SharedArrayPool | None=None, ready_event=None):
        xp = self.backend.xp
        stream = self.backend.recognizer_stream if self.backend.is_cuda else None
        if not crops:
            empty = np.zeros((0, 0, 3), dtype=np.float32)
            output = (shared_pool.copy_from(empty) if shared_pool is not None else SharedArrayOwner.copy_from(empty)) if shared else empty
            if async_transfer and self.backend.is_cuda:
                event = xp.cuda.Event(disable_timing=True)
                event.record(stream)
                output.set_pending_event(event)
                return (output, event)
            return output
        if ready_event is not None and self.backend.is_cuda:
            stream.wait_event(ready_event)
        elif self.backend.is_cuda:
            ready = xp.cuda.Event(disable_timing=True)
            ready.record(self.backend.stream)
            stream.wait_event(ready)
        def run_on_stream():
            widths = [min(int(crop.shape[1]), self.max_width) for crop in crops]
            grouped_events = []
            max_frames = 0
            for group, batch, max_w in self._plan(widths):
                group_widths = [widths[index] for index in group]
                images = self._pack(crops, group, widths, max_w, batch)
                run_widths = group_widths + [max_w] * (batch - len(group))
                selected_outputs = self.discrete_output_names if self.use_discrete_outputs else None
                outputs = self._run(images, np.asarray(run_widths, dtype=np.int64), selected_outputs)
                logits = outputs.get('logits')
                if logits is not None:
                    logits = xp.asarray(logits, dtype=xp.float32)
                ids = logits.argmax(axis=-1) if logits is not None else outputs.get('best_ids')
                if ids is None:
                    raise ValueError('recognizer must return logits or best_ids')
                if 'best_prob' in outputs:
                    probabilities = xp.asarray(outputs['best_prob'], dtype=xp.float32)
                elif logits is not None:
                    shifted = logits - logits.max(axis=-1, keepdims=True)
                    exp_logits = xp.exp(shifted)
                    probabilities = exp_logits.max(axis=-1) / exp_logits.sum(axis=-1)
                else:
                    probabilities = None
                lengths = outputs.get('lengths')
                if lengths is None:
                    lengths = xp.asarray([(width + self.frame_stride - 1) // self.frame_stride for width in group_widths], dtype=xp.int32)
                events = collapse_ids(xp, ids, probabilities, lengths)
                grouped_events.append((group, events))
                max_frames = max(max_frames, int(events.shape[1]))
            packed = xp.zeros((len(crops), max_frames, 3), dtype=xp.float32)
            for group, events in grouped_events:
                packed[xp.asarray(group), :events.shape[1], :] = events[:len(group)]
            return packed
        if self.backend.is_cuda:
            with stream:
                packed = run_on_stream()
        else:
            packed = run_on_stream()
        if shared:
            output = shared_pool.allocate(packed.shape, np.float32) if shared_pool is not None else SharedArrayOwner(packed.shape, np.float32)
            if async_transfer and self.backend.is_cuda:
                output.copy_from_device_async(packed, xp, stream)
                event = xp.cuda.Event(disable_timing=True)
                event.record(stream)
                output.set_pending_event(event)
                return (output, event)
            if self.backend.is_cuda:
                xp.asnumpy(packed, out=output.array, stream=stream, blocking=True)
            else:
                np.copyto(output.array, packed, casting='no')
            return output
        if self.backend.is_cuda:
            result = xp.asnumpy(packed, stream=stream, blocking=True)
        else:
            result = np.asarray(packed)
        return result

    def run(self, crops: list[object]) -> list[dict]:
        events = self.run_events(crops)
        return [decode_events(row, self.vocab) for row in events]

