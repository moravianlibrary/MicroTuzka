from __future__ import annotations
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
from microtuzka.alto import build_alto
from microtuzka.core_decode import core_gutter_centers, core_maps_to_regions, extract_core_lines
from microtuzka.layout import _bounded_main_scale, _decoded_line_heights, _merge_line_fragments, choose_probe_line_height
from microtuzka.pipeline import TARGET_HEIGHT, MicroTuzka, _pitch_calibrate, bbox_from_quad, snap_word_spans
from microtuzka.postprocess import Region
from microtuzka.images import read_image_dpi, resolve_alto_dpi
from microtuzka.text_height import estimate_line_height
from .backend import ArrayBackend, select_backend
from .decode import PageDecoder, estimate_batch_memory_bytes
from .detector import DetectorMaps, GpuDetector
from .crop import GpuCropper, crop_geometry
from .ctc import decode_events
from .ops import page_resize, to_bgr, to_gray
from .recognizer import GpuRecognizer
from .shared import ArrayRef, SharedArrayOwner, SharedArrayPool, SharedBundleOwner, attached_array
_LOGGER = logging.getLogger('microtuzka.gpu')

@dataclass(frozen=True)
class SharedDetectorMaps:
    maps: ArrayRef
    gray: ArrayRef
    encoding: str

@dataclass(frozen=True)
class GpuPage:
    image: object
    page_id: str | None = None
    options: dict | None = None

def _page_source(page):
    return page.image if isinstance(page, GpuPage) else page

def _page_options(page):
    return page.options or {} if isinstance(page, GpuPage) else {}

def _share_detector_maps(payload: DetectorMaps):
    if payload.owners:
        return (SharedDetectorMaps(payload.owners[0].ref, payload.owners[1].ref, payload.encoding), list(payload.owners))
    maps = SharedArrayOwner.copy_from(payload.maps)
    gray = SharedArrayOwner.copy_from(payload.gray)
    return (SharedDetectorMaps(maps.ref, gray.ref, payload.encoding), [maps, gray])

def _share_detector_batch(payloads: list[DetectorMaps]):
    shared, resources = ([], [])
    for payload in payloads:
        descriptor, owners = _share_detector_maps(payload)
        shared.append(descriptor)
        resources.extend(owners)
    return (shared, resources)

def _build_detector(model_path, threads, provider, precision, cache_dir, gpu_mem_limit, trt_workspace_bytes):
    backend = select_backend('cupy')
    return GpuDetector(model_path, backend, provider=provider, threads=threads, precision=precision, trt_cache_dir=cache_dir, gpu_mem_limit=gpu_mem_limit, trt_workspace_bytes=trt_workspace_bytes)

def _build_recognizer(model_path, vocab, threads, max_width, shape_buckets, provider, precision, cache_dir, gpu_mem_limit, trt_workspace_bytes):
    backend = select_backend('cupy')
    return GpuRecognizer(model_path, vocab, backend, provider=provider, threads=threads, max_width=max_width, shape_buckets=shape_buckets, precision=precision, trt_cache_dir=cache_dir, gpu_mem_limit=gpu_mem_limit, trt_workspace_bytes=trt_workspace_bytes)

def _build_decoder():
    backend = select_backend('cupy')
    return PageDecoder(backend)

def _decode_pages(decoder, paths):
    backend = decoder.backend
    if backend.is_cuda:
        with backend.stream:
            decoded = _decode_sources(decoder, paths)
            event = backend.xp.cuda.Event(disable_timing=True)
            event.record(backend.stream)
    else:
        decoded = _decode_sources(decoder, paths)
        event = None
    return decoded, event

def _decode_sources(decoder, sources):
    xp = decoder.backend.xp
    images = [None] * len(sources)
    path_positions = []
    paths = []
    for index, source in enumerate(sources):
        if isinstance(source, (str, Path)):
            path_positions.append(index)
            paths.append(source)
        else:
            images[index] = xp.asarray(source)
    if paths:
        for index, image in zip(path_positions, decoder.decode(paths)):
            images[index] = image
    return images

def _normalize_page(image, xp):
    value = xp.asarray(image)
    if value.ndim not in (2, 3) or (value.ndim == 3 and value.shape[2] not in (3, 4)):
        raise ValueError(f'expected grayscale, BGR, or BGRA image, got {value.shape}')
    if value.dtype != xp.uint8:
        value = xp.clip(value, 0, 255).astype(xp.uint8)
    if value.ndim == 3 and value.shape[2] == 4:
        value = value[:, :, :3]
    return xp.ascontiguousarray(value)

def _prepare_page_task(job):
    regions, page_shape, main_shape = job
    page_h, page_w = map(int, page_shape)
    map_to_original = page_h / int(main_shape[0])
    main_heights = _decoded_line_heights(regions)
    requests, line_specs, block_polygons, layout_lines = ([], [], [], [])
    for region_index, region in enumerate(regions):
        block_polygons.append([[int(round(x * map_to_original)), int(round(y * map_to_original))] for x, y in region.polygon])
        _pitch_calibrate(region.lines)
        for line_index, line in enumerate(region.lines):
            asc, desc = line.heights
            polygon = [[int(round(x * map_to_original)), int(round(y * map_to_original))] for x, y in line.polygon]
            baseline = [[int(round(x * map_to_original)), int(round(y * map_to_original))] for x, y in line.baseline]
            layout_lines.append({'region_index': region_index, 'line_index': line_index, 'baseline': baseline, 'polygon': polygon, 'heights': [float(asc * map_to_original), float(desc * map_to_original)], 'large': bool(getattr(line, 'large', False))})
            line_specs.append({'region_index': region_index, 'polygon': polygon, 'baseline': baseline, 'large': bool(getattr(line, 'large', False))})
            requests.append({'baseline': line.baseline, 'asc': asc, 'desc': desc, 'scale': map_to_original, 'large': bool(getattr(line, 'large', False))})
    geometries, widths = ([], [])
    for request_index, request in enumerate(requests):
        geometry = crop_geometry(request['baseline'], request['asc'], request['desc'], request['scale'])
        if geometry is None or geometry['raw_h'] < 2 or geometry['raw_w'] < 2:
            continue
        geometry['request_index'] = request_index
        geometry['large'] = request['large']
        geometries.append(geometry)
        widths.append(int(geometry['out_w']))
    plan_ref = None
    plan_count = 0
    plan_max_w = 0
    if geometries:
        from .cvcrop import CropPlan
        plan = CropPlan(geometries, np.asarray(widths, dtype=np.int32))
        plan_count, plan_max_w = (plan.count, plan.max_w)
        plan_names = ('raw_h', 'raw_w', 'out_w', 'inverse', 'raw_offsets', 'mode', 'fast_k', 'x_base', 'x_ptr', 'y_ptr', 'x_src', 'x_w', 'y_src', 'y_w', 'x_lin', 'y_lin')
        bundle = SharedBundleOwner({f'plan_{name}': getattr(plan, name) for name in plan_names})
        plan_ref = bundle.detach_for_transfer()
    return {'geometries': geometries, 'widths': widths, 'plan_ref': plan_ref, 'plan_count': plan_count, 'plan_max_w': plan_max_w, 'line_specs': line_specs, 'block_polygons': block_polygons, 'layout_lines': layout_lines, 'map_to_original': map_to_original, 'main_median_line_height': float(np.median(main_heights)) if main_heights.size else None}

def _assemble_page_task(job):
    events_ref = job['events_ref']
    crops_ref = job['crops_ref']
    with attached_array(events_ref) as event_rows, attached_array(crops_ref) as crop_bytes:
        page_id = job['page_id']
        page_options = job['page_options']
        page_h, page_w = map(int, job['page_shape'])
        blocks = [{'polygon': polygon, 'lines': []} for polygon in job['block_polygons']]
        for event_index, crop_width, crop_offset, matrix, line_spec in zip(job['event_indices'], job['crop_widths'], job['crop_offsets'], job['matrices'], job['line_specs']):
            result = decode_events(event_rows[event_index], job['vocab'])
            confidence = float(result['confidence'])
            text = result['text']
            crop = np.ndarray((TARGET_HEIGHT, int(crop_width)), dtype=np.uint8, buffer=crop_bytes, offset=int(crop_offset), strides=(int(job['crop_storage_width']), 1))
            words = []
            if job['junk_threshold'] > 0 and confidence < job['junk_threshold']:
                text = ''
            else:
                spans = [(min(int(round(start * job['frame_stride'])), crop.shape[1] - 1), min(int(round((end + 1) * job['frame_stride'])), crop.shape[1])) for _, start, end, _ in result['words']]
                spans = snap_word_spans(crop, spans)
                for (word_text, _, _, word_conf), (x1, x2) in zip(result['words'], spans):
                    left, top, width, height = bbox_from_quad(x1, 0, x2, TARGET_HEIGHT, matrix)
                    left, top = (max(0, left), max(0, top))
                    width = min(page_w - left, width)
                    height = min(page_h - top, height)
                    if width > 0 and height > 0:
                        words.append({'text': word_text, 'hpos': left, 'vpos': top, 'width': width, 'height': height, 'conf': float(word_conf)})
            if not text.strip():
                continue
            hpos, vpos, width, height = MicroTuzka._rect(line_spec['polygon'], page_w, page_h)
            blocks[line_spec['region_index']]['lines'].append({'hpos': hpos, 'vpos': vpos, 'width': width, 'height': height, 'transcription': text, 'baseline': line_spec['baseline'], 'polygon': line_spec['polygon'], 'conf': confidence, 'words': words, 'large': line_spec['large']})
    for block in blocks:
        for line in block['lines']:
            line['words'] = [word for word in line['words'] if word['text']]
    blocks = [block for block in blocks if block['lines']]
    text = '\n\n'.join(('\n'.join((line['transcription'] for line in block['lines'])) for block in blocks)).rstrip() + '\n'
    alto_blocks = [{'polygon': block['polygon'], 'lines': [{'hpos': line['hpos'], 'vpos': line['vpos'], 'width': line['width'], 'height': line['height'], 'conf': line['conf'], 'words': line['words']} for line in block['lines']]} for block in blocks]
    lines = [line for block in blocks for line in block['lines']]
    image_dpi = page_options.get('image_dpi')
    if image_dpi is None and job['image_path']:
        image_dpi = read_image_dpi(job['image_path'])
    dpi = resolve_alto_dpi(page_options.get('alto_dpi', job['alto_dpi']), image_dpi,
                           page_w, page_options.get('alto_page_width_mm', job['alto_page_width_mm']))
    alto = build_alto(page_id, page_h, page_w, alto_blocks, software_name=job['recognizer_name'], layout_name=job['detector_name'], profile=page_options.get('alto_profile', 'ndk'), source_file=page_id, source_identifier=page_options.get('source_identifier'), page_confidence=float(np.mean([line['conf'] for line in lines]) if lines else 0.0), physical_img_nr=page_options.get('physical_img_nr'), layout_scale=job['main_scale'], language=page_options.get('alto_language', job['alto_language']), dpi=dpi, agency=page_options.get('alto_agency', job['alto_agency']), font_family=page_options.get('alto_font_family', job['alto_font_family']))
    result = {'page_id': page_id, 'width': page_w, 'height': page_h, 'text': text, 'blocks': blocks, 'alto': alto, 'meta': {'recognizer': job['recognizer_name'], 'detector': job['detector_name'], 'language': page_options.get('alto_language', job['alto_language'])}}
    if page_options.get('return_layout', job['return_layout']):
        result['layout_lines'] = job['layout_lines']
    return result

def _decode_probe_task(payload: DetectorMaps):
    if isinstance(payload, SharedDetectorMaps):
        with attached_array(payload.maps) as packed, attached_array(payload.gray) as gray:
            maps = DetectorMaps(packed, gray, payload.encoding).decoded()
            lines = extract_core_lines(maps, page_gray=gray)
            lines = _merge_line_fragments(lines, np.maximum(maps[:, :, 4], 0), barriers=core_gutter_centers(maps, gray))
            return {'lines': lines, 'regions': [Region(lines=lines)] if lines else [], 'line_heights': [sum(line.heights) for line in lines if sum(line.heights) > 0], 'line_count': len(lines)}
    maps = payload.decoded()
    lines = _merge_line_fragments(extract_core_lines(maps, page_gray=payload.gray), np.maximum(maps[:, :, 4], 0), barriers=core_gutter_centers(maps, payload.gray))
    return {'lines': lines, 'regions': [Region(lines=lines)] if lines else [], 'line_heights': [sum(line.heights) for line in lines if sum(line.heights) > 0], 'line_count': len(lines)}

def _decode_regions_task(job):
    from microtuzka.large_text import apply_probe_large_text
    payload, probe_regions, probe_to_main, main_scale, page_size, target_height, is_recheck = job
    if isinstance(payload, SharedDetectorMaps):
        with attached_array(payload.maps) as packed, attached_array(payload.gray) as gray:
            maps = DetectorMaps(packed, gray, payload.encoding).decoded()
            regions = core_maps_to_regions(maps, gray)
            main_shape = tuple(map(int, gray.shape))
            heights = _decoded_line_heights(regions)
            merged = apply_probe_large_text(regions, probe_regions, probe_to_main, gray, maps)
    else:
        maps = payload.decoded()
        regions = core_maps_to_regions(maps, payload.gray)
        main_shape = tuple(map(int, payload.gray.shape))
        heights = _decoded_line_heights(regions)
        merged = apply_probe_large_text(regions, probe_regions, probe_to_main, payload.gray, maps)
    median = float(np.median(heights)) if heights.size else None
    can_recheck = heights.size >= 5 or (heights.size > 0 and median is not None and (0.5 * target_height <= median <= 2.0 * target_height))
    recheck_scale = None
    if can_recheck and median is not None and (median < 0.8 * target_height or median > 1.25 * target_height):
        corrected = _bounded_main_scale(main_scale * target_height / max(median, 0.001), *page_size, target_height)
        if abs(corrected - main_scale) > max(1e-06, main_scale * 0.02):
            recheck_scale = corrected
    prepared = None
    if is_recheck or recheck_scale is None:
        prepared = _prepare_page_task((merged, page_size, main_shape))
    return prepared, heights, median, recheck_scale

def _scale_decision_task(job):
    gray_ref, line_heights, line_count, page_size, probe_scale, target_height, scale_policy = job
    heights = np.asarray(line_heights, dtype=np.float32)
    probe_median = float(np.median(heights)) if heights.size else None
    reliable = heights.size >= 5
    fallback_estimate = None
    fallback_confidence = 0.0
    if not reliable or scale_policy == 'probe_checked':
        with attached_array(gray_ref) as gray:
            estimate, confidence = estimate_line_height(gray)
        fallback_estimate = float(estimate) if np.isfinite(estimate) and estimate > 0 else None
        fallback_confidence = float(confidence) if np.isfinite(confidence) else 0.0
    probe_original = probe_median / probe_scale if probe_median is not None else None
    if scale_policy == 'probe_checked':
        line_height, source = choose_probe_line_height(probe_original, int(line_count), fallback_estimate, fallback_confidence, target_height, min_conflict_confidence=0.25, conflict_ratio=2.0, fallback_min_confidence=0.5)
    elif reliable:
        line_height, source = (probe_original, 'decoded_lines')
    elif fallback_estimate is not None and fallback_confidence >= 0.5:
        line_height, source = (fallback_estimate, 'classical')
    else:
        line_height, source = (target_height, 'identity_fallback')
    height, width = page_size
    scale = _bounded_main_scale(target_height / max(line_height, 0.001), height, width, target_height)
    return {'main_scale': float(scale)}

class _DecodeRequest:
    def __init__(self, payloads, fn, executor, resources=None):
        self.resources = resources or []
        if executor is None:
            self.futures = []
            for item in payloads:
                future = Future()
                value = fn(item)
                future.set_result(value)
                self.futures.append(future)
        else:
            self.futures = [executor.submit(fn, item) for item in payloads]

    def done(self) -> bool:
        return all((future.done() for future in self.futures))

    def result(self):
        try:
            return [future.result() for future in self.futures]
        except BaseException:
            wait(self.futures)
            raise
        finally:
            self.release()

    def release(self):
        for resource in self.resources:
            resource.release()
        self.resources.clear()

class _CudaEventsRequest:

    def __init__(self, events):
        self.events = [event for event in events if event is not None]

    def done(self) -> bool:
        return all((bool(event.done) for event in self.events))

    def result(self):
        return None

class _FutureRequest:

    def __init__(self, future):
        self.future = future

    def done(self) -> bool:
        return self.future.done()

    def result(self):
        return self.future.result()

def _page_id(value) -> str:
    if isinstance(value, GpuPage):
        if value.page_id:
            return str(value.page_id)
        value = value.image
    return Path(value).name if isinstance(value, (str, Path)) else 'page'

class GpuMicroTuzka:

    def __init__(self, det_path: str | Path, rec_path: str | Path, vocab_path: str | Path, device: str='cuda', provider: str='tensorrt', cpu_workers: int=1, cpu_executor: Executor | None=None, threads: int=1, junk_threshold: float=0.0, alto_dpi: int=0, alto_agency: str='', alto_language: str='ces', alto_font_family: str='Unknown', alto_page_width_mm: float=0.0, scale_policy: str='probe_checked', max_width: int=3400, rec_shape_buckets: bool=True, precision: str='fp32', trt_cache_dir: str | Path | None=None, gpu_mem_limit: int=4 * 1024 ** 3, trt_workspace_bytes: int=1024 * 1024 ** 2, memory_budget_bytes: int | None=None, blocking_sync: bool | None=None, rec_precision: str='fp16'):
        if device != 'cuda':
            raise ValueError("GPU inference requires device='cuda'")
        if scale_policy not in {'probe', 'probe_checked'}:
            raise ValueError(f'GPU pipeline does not support scale policy {scale_policy!r}')
        if provider not in {'cuda', 'tensorrt'}:
            raise ValueError(f'unknown ONNX Runtime provider {provider!r}')
        if precision not in {'fp32', 'fp16'}:
            raise ValueError(f'unknown inference precision {precision!r}')
        if rec_precision not in {'fp32', 'fp16'}:
            raise ValueError(f'unknown recognizer precision {rec_precision!r}')
        self.det_path = Path(det_path)
        self.rec_path = Path(rec_path)
        self.vocab_path = Path(vocab_path)
        self.scale_policy = scale_policy
        self.junk_threshold = float(junk_threshold)
        self.alto_dpi = int(alto_dpi)
        self.alto_font_family = str(alto_font_family)
        self.alto_agency = str(alto_agency)
        self.alto_language = str(alto_language)
        self.alto_page_width_mm = float(alto_page_width_mm)
        self.cpu_executor = cpu_executor
        self.cpu_workers = max(1, int(cpu_workers))
        self.requested_provider = provider
        self.provider_kind = provider
        self.precision = precision
        self.gpu_mem_limit = int(gpu_mem_limit)
        self.trt_workspace_bytes = int(trt_workspace_bytes)
        self.memory_budget_bytes = None if memory_budget_bytes is None else int(memory_budget_bytes)
        try:
            self.backend = select_backend('cupy', blocking_sync=blocking_sync)
        except Exception as error:
            raise RuntimeError('GPU mode requires the GPU extra, an NVIDIA CUDA device, and a compatible driver') from error
        available = ort.get_available_providers()
        can_cuda = self.backend.is_cuda and 'CUDAExecutionProvider' in available
        can_trt = self.backend.is_cuda and 'TensorrtExecutionProvider' in available
        if not self.backend.is_cuda:
            raise RuntimeError('GPU mode was selected but no CUDA device is available; install the GPU dependencies and check the NVIDIA driver')
        actual_provider = self.provider_kind
        if actual_provider == 'tensorrt' and (not can_trt):
            if can_cuda:
                _LOGGER.warning('TensorRT is unavailable; falling back to CUDA FP32')
                actual_provider = 'cuda'
                self.precision = 'fp32'
            else:
                raise RuntimeError('GPU mode requires TensorRT or CUDA execution providers')
        if actual_provider != 'tensorrt':
            self.precision = 'fp32'
        if actual_provider == 'cuda' and (not can_cuda):
            if provider == 'cuda':
                raise RuntimeError('CUDAExecutionProvider could not be selected')
        self.gpu_enabled = bool(actual_provider in {'cuda', 'tensorrt'} and (can_cuda if actual_provider == 'cuda' else can_trt))
        if provider == 'cuda' and (not self.gpu_enabled):
            raise RuntimeError('CUDAExecutionProvider could not be selected')
        if provider == 'tensorrt' and (not self.gpu_enabled):
            raise RuntimeError('TensorrtExecutionProvider could not be selected')
        data = json.loads(self.vocab_path.read_text(encoding='utf-8'))
        self.vocab = list(data['characters'])
        if len(self.vocab) != 233:
            raise ValueError(f'MicroTuzka needs 233 vocabulary characters, got {len(self.vocab)}')
        self.backend.xp.get_default_memory_pool().set_limit(size=self.gpu_mem_limit)
        self.shared_pool = SharedArrayPool()
        if trt_cache_dir is None:
            trt_cache_dir = os.environ.get('MICROTUZKA_TRT_CACHE_DIR')
        if trt_cache_dir is None:
            cache_home = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
            trt_cache_dir = cache_home / 'microtuzka' / 'trt'
        trt_cache_dir = Path(trt_cache_dir)
        if actual_provider == 'tensorrt':
            try:
                trt_cache_dir.mkdir(parents=True, exist_ok=True)
                write_check = trt_cache_dir / f'.write-check-{os.getpid()}'
                write_check.write_bytes(b'')
                write_check.unlink()
            except OSError as error:
                raise RuntimeError(f'TensorRT cache directory is not writable: {trt_cache_dir}') from error
        self._detector_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mt-gpu-det')
        self._recognizer_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mt-gpu-rec')
        self._decode_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mt-jpeg-decode')
        self.rec_precision = rec_precision
        if self.rec_precision not in {'fp32', 'fp16'}:
            raise ValueError(f'unknown recognizer precision {self.rec_precision!r}')
        if actual_provider != 'tensorrt':
            self.rec_precision = 'fp32'
        try:
            self.detector = self._detector_executor.submit(_build_detector, self.det_path, threads, actual_provider, self.precision, trt_cache_dir / 'detector', self.gpu_mem_limit, self.trt_workspace_bytes).result()
            self.recognizer = self._recognizer_executor.submit(_build_recognizer, self.rec_path, self.vocab, threads, int(max_width), rec_shape_buckets, actual_provider, self.rec_precision, trt_cache_dir / ('recognizer' if self.rec_precision == 'fp32' else f'recognizer_{self.rec_precision}'), self.gpu_mem_limit, self.trt_workspace_bytes).result()
        except Exception as error:
            if actual_provider != 'tensorrt' or not can_cuda:
                self.close()
                raise
            _LOGGER.warning('TensorRT initialization failed (%s); falling back to CUDA FP32', error)
            import gc
            self.detector = None
            self.recognizer = None
            gc.collect()
            actual_provider = 'cuda'
            self.precision = 'fp32'
            self.rec_precision = 'fp32'
            try:
                self.detector = self._detector_executor.submit(_build_detector, self.det_path, threads, actual_provider, 'fp32', trt_cache_dir / 'detector_cuda_fallback', self.gpu_mem_limit, self.trt_workspace_bytes).result()
                self.recognizer = self._recognizer_executor.submit(_build_recognizer, self.rec_path, self.vocab, threads, int(max_width), rec_shape_buckets, actual_provider, 'fp32', trt_cache_dir / 'recognizer_cuda_fallback', self.gpu_mem_limit, self.trt_workspace_bytes).result()
            except Exception:
                self.close()
                raise
        self.actual_provider = 'tensorrt' if self.detector.provider == 'tensorrt' and self.recognizer.provider == 'tensorrt' else 'cuda'
        self.session_providers = {'detector': list(self.detector.session_providers), 'recognizer': list(self.recognizer.session_providers)}
        if self.actual_provider != actual_provider:
            _LOGGER.warning('Detector and recognizer providers differ; reporting %s', self.actual_provider)
        self.decoder = self._decode_executor.submit(_build_decoder).result()
        self.cropper = GpuCropper(self.backend)
        self.target_height = self.detector.target_line_height
        self.stride = self.detector.stride
        self.device_name = 'cuda'

    def process(self, gray_or_path, return_layout: bool=False, reuse_page_gray: bool=True, *, page_id: str | None=None, **options):
        page = GpuPage(gray_or_path, page_id, {**options, 'return_layout': return_layout})
        return self.process_batch([page], return_layout=return_layout)[0]

    def process_batch(self, pages: list, return_layout: bool=False) -> list[dict]:
        if not pages:
            return []
        return next(self.process_stream([pages], return_layout=return_layout, in_flight=1))

    def process_stream(self, batches, return_layout: bool=False, in_flight: int=2, max_in_flight_bytes: int | None=None):
        source = iter(batches)
        active: deque = deque()
        finished: dict[int, list[dict]] = {}
        next_index = emit_index = 0
        pending_pages = None
        source_done = False
        budget = self.memory_budget_bytes if max_in_flight_bytes is None else int(max_in_flight_bytes)

        def advance(slot, value=None):
            try:
                slot[2] = slot[1].send(value)
            except StopIteration as stop:
                finished[slot[0]] = stop.value
                active.remove(slot)

        def settle(slot):
            request = slot[2]
            if isinstance(request, _DecodeRequest):
                wait(request.futures)
                request.release()
            elif isinstance(request, _FutureRequest):
                try:
                    release_value(request.future.result())
                except BaseException:
                    pass
            elif isinstance(request, _CudaEventsRequest):
                for event in request.events:
                    try:
                        event.synchronize()
                    except BaseException:
                        pass
            try:
                slot[1].close()
            except BaseException:
                pass

        def release_value(value):
            if hasattr(value, 'release'):
                try:
                    value.release()
                except BaseException:
                    pass
                return
            if hasattr(value, 'synchronize'):
                try:
                    value.synchronize()
                except BaseException:
                    pass
                return
            if hasattr(value, 'owners'):
                release_value(value.owners)
            if isinstance(value, (tuple, list)):
                for item in value:
                    release_value(item)
        while True:
            while len(active) < max(1, int(in_flight)):
                if pending_pages is not None:
                    pages = pending_pages
                    pending_pages = None
                elif source_done:
                    break
                else:
                    pages = next(source, None)
                    if pages is None:
                        source_done = True
                        break
                pages = list(pages)
                if not pages:
                    break
                memory_bytes = estimate_batch_memory_bytes(pages) if budget is not None else 0
                admitted_bytes = sum((slot[3] for slot in active))
                if budget is not None and active and (admitted_bytes + memory_bytes > budget):
                    pending_pages = pages
                    break
                slot = [next_index, self._batch_steps(pages, return_layout), None, memory_bytes]
                next_index += 1
                active.append(slot)
                advance(slot)
            while emit_index in finished:
                yield finished.pop(emit_index)
                emit_index += 1
            if not active:
                if not source_done:
                    continue
                self._free_cupy_blocks()
                return
            ready = [slot for slot in active if slot[2].done()]
            if not ready:
                pending = [future for slot in active for future in getattr(slot[2], 'futures', ()) if not future.done()]
                pending.extend((request.future for slot in active if isinstance((request := slot[2]), _FutureRequest) and (not request.future.done())))
                if pending:
                    wait(pending, return_when=FIRST_COMPLETED)
                else:
                    time.sleep(0.001)
                continue
            for slot in ready:
                try:
                    advance(slot, slot[2].result())
                except BaseException:
                    for pending_slot in list(active):
                        settle(pending_slot)
                        if pending_slot in active:
                            active.remove(pending_slot)
                    self._free_cupy_blocks()
                    raise

    def _free_cupy_blocks(self):
        if self.backend.is_cuda:
            self.backend.xp.get_default_memory_pool().free_all_blocks()

    def close(self):
        for executor_name in ('_decode_executor', '_detector_executor', '_recognizer_executor'):
            executor = getattr(self, executor_name, None)
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=False)
                setattr(self, executor_name, None)
        if self.backend.is_cuda:
            for stream in (self.backend.stream, self.backend.detector_stream, self.backend.recognizer_stream):
                stream.synchronize()
        pool = getattr(self, 'shared_pool', None)
        if pool is not None:
            pool.close(force=True)
            self.shared_pool = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _batch_steps(self, pages: list, return_layout: bool):
        if self.backend.is_cuda:
            with self.backend.stream:
                return (yield from self._batch_steps_impl(pages, return_layout))
        return (yield from self._batch_steps_impl(pages, return_layout))

    def _batch_steps_impl(self, pages: list, return_layout: bool):
        page_sources = [_page_source(page) for page in pages]
        decode_future = self._decode_executor.submit(_decode_pages, self.decoder, page_sources)
        decoded_sources, decode_event = (yield _FutureRequest(decode_future))
        page_ids = [_page_id(page) for page in pages]
        xp = self.backend.xp
        if decode_event is not None:
            self.backend.stream.wait_event(decode_event)
        page_images = [_normalize_page(image, xp) for image in decoded_sources]
        page_grays = [to_gray(image) for image in page_images]
        page_sizes = [(int(gray.shape[0]), int(gray.shape[1])) for gray in page_grays]
        gray_owners = [self.shared_pool.allocate(gray.shape, np.uint8) for gray in page_grays]
        for gray, owner in zip(page_grays, gray_owners):
            owner.copy_from_device_async(gray, xp, self.backend.stream)
        estimator_event = xp.cuda.Event(disable_timing=True)
        estimator_event.record(self.backend.stream)
        probe_scales = [min(512.0 / max(height, width), 1.0) for height, width in page_sizes]
        probe_images = [page_resize(image, scale) for image, scale in zip(page_images, probe_scales)]
        probe_grays = [to_gray(image) for image in probe_images]
        probe_sizes = [(int(gray.shape[0]), int(gray.shape[1])) for gray in probe_grays]
        probe_ready_event = xp.cuda.Event(disable_timing=True)
        probe_ready_event.record(self.backend.stream)
        probe_future = self._detector_executor.submit(self.detector.infer_batch, probe_grays, self.shared_pool, probe_ready_event)
        probe_maps_payloads = (yield _FutureRequest(probe_future))
        yield _CudaEventsRequest([probe_maps_payloads[-1].transfer_event if probe_maps_payloads else None])
        del probe_images, probe_grays
        shared_probe_maps, probe_resources = _share_detector_batch(probe_maps_payloads)
        probe_decode_batch = (yield _DecodeRequest(shared_probe_maps, _decode_probe_task, self.cpu_executor, probe_resources))
        probe_regions_batch = [result['regions'] for result in probe_decode_batch]
        del probe_maps_payloads
        yield _CudaEventsRequest([estimator_event])
        del page_grays
        scale_jobs = []
        for index, (owner, result) in enumerate(zip(gray_owners, probe_decode_batch)):
            scale_jobs.append((owner.ref, result['line_heights'], result['line_count'], page_sizes[index], probe_scales[index], self.target_height, self.scale_policy))
        probe_info = (yield _DecodeRequest(scale_jobs, _scale_decision_task, self.cpu_executor, gray_owners))
        main_scales = [float(info['main_scale']) for info in probe_info]
        main_images = [page_resize(image, scale) for image, scale in zip(page_images, main_scales)]
        main_grays = [to_gray(image) for image in main_images]
        main_ready_event = xp.cuda.Event(disable_timing=True)
        main_ready_event.record(self.backend.stream)
        main_future = self._detector_executor.submit(self.detector.infer_batch, main_grays, self.shared_pool, main_ready_event)
        main_payloads = (yield _FutureRequest(main_future))
        yield _CudaEventsRequest([main_payloads[-1].transfer_event if main_payloads else None])
        main_jobs, main_resources = ([], [])
        for index, payload in enumerate(main_payloads):
            descriptor, owners = _share_detector_maps(payload)
            main_resources.extend(owners)
            main_jobs.append((descriptor, probe_regions_batch[index], main_scales[index] / probe_scales[index], main_scales[index], page_sizes[index], self.target_height, False))
        decoded_batch = (yield _DecodeRequest(main_jobs, _decode_regions_task, self.cpu_executor, main_resources))
        prepared_batch = [decoded[0] for decoded in decoded_batch]
        recheck_scales = [decoded[3] for decoded in decoded_batch]
        recheck_indices = [index for index, value in enumerate(recheck_scales) if value is not None]
        for index in recheck_indices:
            main_scales[index] = float(recheck_scales[index])
        recheck_payloads = []
        recheck_images, recheck_grays = ([], [])
        if recheck_indices:
            recheck_images = [page_resize(page_images[index], main_scales[index]) for index in recheck_indices]
            recheck_grays = [to_gray(image) for image in recheck_images]
            recheck_ready_event = xp.cuda.Event(disable_timing=True)
            recheck_ready_event.record(self.backend.stream)
            recheck_future = self._detector_executor.submit(self.detector.infer_batch, recheck_grays, self.shared_pool, recheck_ready_event)
            recheck_payloads = (yield _FutureRequest(recheck_future))
            yield _CudaEventsRequest([recheck_payloads[-1].transfer_event if recheck_payloads else None])
            recheck_jobs, recheck_resources = ([], [])
            for index, payload in zip(recheck_indices, recheck_payloads):
                descriptor, owners = _share_detector_maps(payload)
                recheck_resources.extend(owners)
                recheck_jobs.append((descriptor, probe_regions_batch[index], main_scales[index] / probe_scales[index], main_scales[index], page_sizes[index], self.target_height, True))
            rechecked_data = (yield _DecodeRequest(recheck_jobs, _decode_regions_task, self.cpu_executor, recheck_resources))
            for index, payload, decoded in zip(recheck_indices, recheck_payloads, rechecked_data):
                main_payloads[index] = payload
                prepared_batch[index] = decoded[0]
        del main_images, main_grays
        del recheck_images, recheck_grays
        self._free_cupy_blocks()
        crop_batches, all_crops, per_page = ([], [], [])
        for page_index, prepared in enumerate(prepared_batch):
            batch = self.cropper.crop_prepared(to_bgr(page_images[page_index]), prepared)
            page_images[page_index] = None
            crop_batches.append(batch)
            event_indices = []
            widths = []
            matrices = []
            line_specs = []
            for crop_index, request_index in enumerate(batch.request_indices):
                event_indices.append(len(all_crops))
                all_crops.append(batch.crop(crop_index))
                widths.append(int(batch.widths[crop_index]))
                matrices.append(batch.matrices[crop_index])
                line_specs.append(prepared['line_specs'][request_index])
            per_page.append({'event_indices': event_indices, 'crop_widths': widths, 'matrices': matrices, 'line_specs': line_specs, 'crop_storage_width': int(batch.images.shape[2])})
        recognition_ready_event = xp.cuda.Event(disable_timing=True)
        recognition_ready_event.record(self.backend.stream)
        recognition_future = self._recognizer_executor.submit(self.recognizer.run_events, all_crops, True, True, self.shared_pool, recognition_ready_event)
        events_owner, recognition_event = (yield _FutureRequest(recognition_future))
        crop_copy_event = None
        total_crop_bytes = sum((int(batch.images.nbytes) for batch in crop_batches))
        crops_owner = self.shared_pool.allocate((total_crop_bytes,), np.uint8)
        crop_offset = 0
        for page_index, batch in enumerate(crop_batches):
            storage_width = int(batch.images.shape[2])
            per_page[page_index]['crop_offsets'] = [crop_offset + index * TARGET_HEIGHT * storage_width for index in range(len(batch.widths))]
            if batch.images.nbytes:
                crops_owner.copy_from_device_async_at(batch.images, xp, self.backend.stream, crop_offset)
            crop_offset += int(batch.images.nbytes)
        if total_crop_bytes:
            crop_copy_event = xp.cuda.Event(disable_timing=True)
            crop_copy_event.record(self.backend.stream)
            crops_owner.set_pending_event(crop_copy_event)
        for batch in crop_batches:
            for resource in batch.resources:
                resource.release()
            batch.resources.clear()
        jobs = []
        for index, (prepared, page_info) in enumerate(zip(prepared_batch, per_page)):
            image = page_sources[index]
            page_options = _page_options(pages[index])
            jobs.append({'events_ref': events_owner.ref, 'crops_ref': crops_owner.ref, **page_info, 'page_options': page_options, 'page_id': page_ids[index], 'page_shape': page_sizes[index], 'block_polygons': prepared['block_polygons'], 'layout_lines': prepared['layout_lines'], 'main_scale': float(main_scales[index]), 'image_path': str(image) if isinstance(image, (str, Path)) else None, 'vocab': self.vocab, 'frame_stride': self.recognizer.frame_stride, 'junk_threshold': self.junk_threshold, 'alto_dpi': self.alto_dpi, 'alto_agency': self.alto_agency, 'alto_language': self.alto_language, 'alto_font_family': self.alto_font_family, 'alto_page_width_mm': self.alto_page_width_mm, 'recognizer_name': self.rec_path.name, 'detector_name': self.det_path.name, 'return_layout': return_layout})
        yield _CudaEventsRequest([recognition_event])
        yield _CudaEventsRequest([crop_copy_event])
        all_crops.clear()
        crop_batches.clear()
        self._free_cupy_blocks()
        results = (yield _DecodeRequest(jobs, _assemble_page_task, self.cpu_executor, [events_owner, crops_owner]))
        del page_images, main_payloads
        del recheck_payloads, crop_batches, all_crops
        self._free_cupy_blocks()
        return results
