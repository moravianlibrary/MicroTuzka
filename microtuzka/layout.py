from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .core_decode import core_gutter_centers, core_maps_to_regions, extract_core_lines
from .large_text import apply_probe_large_text
from .postprocess import Region, _merge_line_fragments
from .text_height import estimate_line_height


PROBE_FALLBACK_MIN_CONFIDENCE = 0.5
PROBE_CLASSICAL_CONFLICT_RATIO = 1.5
PROBE_LOW_CONFIDENCE_MIN = 0.25
PROBE_LOW_CONFIDENCE_HEADROOM = 1.5


def _session_options(threads: int) -> ort.SessionOptions:
    if threads < 1 or threads > 64:
        raise ValueError("threads must be between 1 and 64")
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = max(1, int(threads) // 2)
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -80, 80)))


class LayoutEngine:
    def __init__(self, model_path: str | Path, threads: int = 1):
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=_session_options(threads),
            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get("det_contract") != "core":
            raise ValueError(f"detector {self.model_path.name} must declare det_contract=core")
        try:
            self.target_line_height = float(metadata["target_line_height_px"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("detector metadata must declare target_line_height_px") from exc
        if not np.isfinite(self.target_line_height) or self.target_line_height <= 0:
            raise ValueError(f"invalid detector target line height {self.target_line_height}")
        output_stride = int(metadata.get("output_stride", "1"))
        if output_stride != 1:
            raise ValueError(f"detector output_stride must be 1, found {output_stride}")
        self._validate_model()

    def _validate_model(self) -> None:
        image = np.zeros((1, 3, 64, 96), dtype=np.float32)
        output = self.session.run([self.output_name], {self.input_name: image})[0]
        if output.ndim != 4 or output.shape[1] != 5:
            raise ValueError(f"detector must return NCHW maps with five channels, got {output.shape}")
        if output.shape[2:] != image.shape[2:]:
            raise ValueError(f"detector must return full-resolution maps, got {output.shape}")

    def maps(self, gray_or_bgr: np.ndarray) -> np.ndarray:
        image = np.asarray(gray_or_bgr)
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim != 2:
            raise ValueError(f"layout input must be gray or BGR, got shape {image.shape}")
        height, width = image.shape
        pad_h, pad_w = (-height) % 32, (-width) % 32
        image = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")
        tensor = np.repeat(image[None, None], 3, axis=1)
        tensor = tensor.astype(np.float32) / 255.0
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        if raw.shape[0] != 5:
            raise ValueError(f"detector must return five maps, got {raw.shape}")
        if raw.shape[1:] != image.shape[:2]:
            raw = cv2.resize(raw.transpose(1, 2, 0), (image.shape[1], image.shape[0]),
                             interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
        maps = raw[:, :height, :width].transpose(1, 2, 0).astype(np.float32, copy=False)
        maps[:, :, 0] = _sigmoid(maps[:, :, 0])
        maps[:, :, 4] = _sigmoid(maps[:, :, 4])
        return np.ascontiguousarray(maps)

    def extract_lines(self, maps: np.ndarray, page_gray: np.ndarray | None = None):
        return extract_core_lines(maps, page_gray=page_gray)

    def gutter_centers(self, maps: np.ndarray, page_gray: np.ndarray | None = None):
        return core_gutter_centers(maps, page_gray)

    def regions(self, maps: np.ndarray, page_gray: np.ndarray | None = None):
        return core_maps_to_regions(maps, page_gray)


def _decoded_line_heights(regions) -> np.ndarray:
    return np.asarray([sum(line.heights) for region in regions for line in region.lines
                       if np.isfinite(sum(line.heights)) and sum(line.heights) > 0],
                      dtype=np.float32)


def _bounded_main_scale(scale: float, height: int, width: int,
                        target_height: float) -> float:
    long_side = max(height, width)
    max_upscale, max_side = ((3.0, 4096.0) if target_height > 12.0 else (2.0, 2560.0))
    bounded = min(float(scale), max_upscale, max_side / long_side)
    return max(bounded, 1.0 / long_side)


def choose_probe_line_height(probe_height: float | None, probe_line_count: int,
                             classical_height: float | None,
                             classical_confidence: float,
                             target_height: float,
                             min_conflict_confidence: float = PROBE_FALLBACK_MIN_CONFIDENCE,
                             conflict_ratio: float = PROBE_CLASSICAL_CONFLICT_RATIO,
                             fallback_min_confidence: float = PROBE_FALLBACK_MIN_CONFIDENCE
                             ) -> tuple[float, str]:
    classical_conflict_reliable = (
        classical_height is not None and np.isfinite(classical_height) and
        classical_height > 0 and classical_confidence >= min_conflict_confidence)
    classical_fallback_reliable = (
        classical_height is not None and np.isfinite(classical_height) and
        classical_height > 0 and classical_confidence >= fallback_min_confidence)
    probe_reliable = (probe_height is not None and np.isfinite(probe_height) and
                      probe_height > 0 and probe_line_count >= 5)
    if probe_reliable:
        if (classical_conflict_reliable and
                probe_height >= classical_height * conflict_ratio):
            return float(classical_height), "classical_probe_conflict"
        return float(probe_height), "decoded_lines"
    if classical_fallback_reliable:
        return float(classical_height), "classical_fallback"
    classical_usable = (
        classical_height is not None and np.isfinite(classical_height) and
        classical_height > 0 and classical_confidence >= PROBE_LOW_CONFIDENCE_MIN)
    if classical_usable and classical_height > target_height * PROBE_LOW_CONFIDENCE_HEADROOM:
        return (float(classical_height) / PROBE_LOW_CONFIDENCE_HEADROOM,
                "classical_low_confidence")
    return float(target_height), "identity_fallback"


def _page_resize(gray: np.ndarray, scale: float) -> np.ndarray:
    height, width = gray.shape[:2]
    target = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    if target == (width, height):
        return gray
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, target, interpolation=interpolation)


def detect_layout(engine: LayoutEngine, image: np.ndarray,
                  page_gray: np.ndarray | None = None):
    target_height = engine.target_line_height
    if not np.isfinite(target_height) or target_height <= 0:
        raise ValueError(f"target line height must be finite and positive, got {target_height}")
    image = np.asarray(image)
    height, width = image.shape[:2]
    if page_gray is None:
        page_gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        page_gray = np.asarray(page_gray)
    if page_gray.shape != (height, width):
        raise ValueError(f"page_gray shape {page_gray.shape} does not match image {(height, width)}")

    probe_scale = min(512.0 / max(height, width), 1.0)
    probe_image = _page_resize(image, probe_scale)
    probe_gray = (probe_image if probe_image.ndim == 2 else
                  cv2.cvtColor(probe_image, cv2.COLOR_BGR2GRAY))
    probe_maps = engine.maps(probe_image)
    probe_lines = engine.extract_lines(probe_maps, probe_gray)
    probe_lines = _merge_line_fragments(
        probe_lines, np.maximum(probe_maps[:, :, 4], 0),
        barriers=engine.gutter_centers(probe_maps, probe_gray))
    probe_regions = [Region(lines=probe_lines)] if probe_lines else []
    heights = _decoded_line_heights(probe_regions)
    probe_median = float(np.median(heights)) if heights.size else None
    decoded_reliable = heights.size >= 5

    estimate, confidence = estimate_line_height(page_gray)
    fallback_estimate = float(estimate) if np.isfinite(estimate) and estimate > 0 else None
    fallback_confidence = float(confidence) if np.isfinite(confidence) else 0.0
    probe_height_original = (probe_median / probe_scale if probe_median is not None else None)
    line_height_original, _ = choose_probe_line_height(
        probe_height_original, len(probe_lines), fallback_estimate,
        fallback_confidence, target_height,
        min_conflict_confidence=0.25,
        conflict_ratio=2.0,
        fallback_min_confidence=PROBE_FALLBACK_MIN_CONFIDENCE)

    main_scale = _bounded_main_scale(target_height / max(line_height_original, 1e-3),
                                     height, width, target_height)
    main_image = _page_resize(image, main_scale)
    main_gray = (main_image if main_image.ndim == 2 else
                 cv2.cvtColor(main_image, cv2.COLOR_BGR2GRAY))
    main_maps = engine.maps(main_image)
    fine_regions = engine.regions(main_maps, main_gray)
    initial_main_heights = _decoded_line_heights(fine_regions)
    initial_main_median = (float(np.median(initial_main_heights))
                           if initial_main_heights.size else None)
    can_recheck = (initial_main_heights.size >= 5 or
                   (initial_main_heights.size > 0 and initial_main_median is not None and
                    0.5 * target_height <= initial_main_median <= 2.0 * target_height))
    if (can_recheck and initial_main_median is not None and
            (initial_main_median < 0.8 * target_height or
             initial_main_median > 1.25 * target_height)):
        corrected_scale = _bounded_main_scale(
            main_scale * target_height / max(initial_main_median, 1e-3),
            height, width, target_height)
        if abs(corrected_scale - main_scale) > max(1e-6, main_scale * 0.02):
            main_scale = corrected_scale
            main_image = _page_resize(image, main_scale)
            main_gray = (main_image if main_image.ndim == 2 else
                         cv2.cvtColor(main_image, cv2.COLOR_BGR2GRAY))
            main_maps = engine.maps(main_image)
            fine_regions = engine.regions(main_maps, main_gray)

    regions = apply_probe_large_text(
        fine_regions, probe_regions, main_scale / probe_scale, main_gray,
        main_maps)
    return regions, main_gray, main_maps, main_scale
