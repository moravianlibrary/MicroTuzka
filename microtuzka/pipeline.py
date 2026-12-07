from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .alto import build_alto
from .images import read_image_dpi, resolve_alto_dpi
from .large_text import stretch_crop
from .layout import LayoutEngine, _session_options, detect_layout


TARGET_HEIGHT = 40
MAX_RECOGNIZER_WIDTH = 3400


def extract_crop(image_bgr: np.ndarray, baseline: list, asc: float, desc: float,
                 scale: float = 1.0, endpoint_ext: float = 0.0):
    if baseline is None or not baseline:
        return None, None
    points = np.asarray([(x * scale, y * scale) for x, y in baseline], dtype=np.float64)
    asc_px = max(3.0, float(asc)) * scale
    desc_px = max(2.0, float(desc)) * scale
    total_h = asc_px + desc_px
    if len(points) >= 2:
        vx, vy, cx, cy = cv2.fitLine(points.reshape(-1, 1, 2).astype(np.float32),
                                     cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        vx, vy, cx, cy = map(float, (vx, vy, cx, cy))
    else:
        vx, vy = 1.0, 0.0
        cx, cy = map(float, points[0])
    if vx < 0:
        vx, vy = -vx, -vy
    line_w = max(1, int(np.hypot(*(points[-1] - points[0]))))
    norm = max(1e-9, np.hypot(vx, vy))
    dx, dy = vx / norm, vy / norm
    px, py = dy, -dx
    half_w = line_w / 2.0 + endpoint_ext * total_h
    src = np.asarray([
        [cx - half_w * dx + asc_px * px, cy - half_w * dy + asc_px * py],
        [cx + half_w * dx + asc_px * px, cy + half_w * dy + asc_px * py],
        [cx + half_w * dx - desc_px * px, cy + half_w * dy - desc_px * py],
        [cx - half_w * dx - desc_px * px, cy - half_w * dy - desc_px * py],
    ], dtype=np.float32)
    dst_h = int(round(total_h))
    dst_w = int(round(line_w + 2 * endpoint_ext * total_h))
    dst = np.asarray([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]], dtype=np.float32)
    inverse = cv2.getPerspectiveTransform(dst, src)
    forward = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(image_bgr, forward, (dst_w, dst_h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        return None, None
    resize_scale = TARGET_HEIGHT / crop.shape[0]
    resize_w = max(1, int(crop.shape[1] * resize_scale))
    crop = cv2.resize(crop, (resize_w, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resize_inverse = np.asarray([[1 / resize_scale, 0, 0],
                                 [0, 1 / resize_scale, 0], [0, 0, 1]], dtype=np.float64)
    return gray, inverse @ resize_inverse


def bbox_from_quad(x1: float, y1: float, x2: float, y2: float,
                   matrix: np.ndarray) -> tuple[int, int, int, int]:
    corners = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                         dtype=np.float64).reshape(-1, 1, 2)
    original = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
    left = int(np.floor(original[:, 0].min()))
    top = int(np.floor(original[:, 1].min()))
    right = int(np.ceil(original[:, 0].max()))
    bottom = int(np.ceil(original[:, 1].max()))
    return left, top, right - left, bottom - top


def _ink_columns(crop: np.ndarray) -> np.ndarray | None:
    if crop.dtype == np.uint8 and crop.size:
        histogram = np.bincount(crop.reshape(-1), minlength=256)
        cumulative = np.cumsum(histogram)
        positions = np.asarray((0.01, 0.90), dtype=np.float64) * (crop.size - 1)
        lower = np.floor(positions).astype(np.intp)
        upper = np.minimum(lower + 1, crop.size - 1)
        selected = np.searchsorted(cumulative, np.concatenate((lower, upper)),
                                   side="right").astype(np.float64)
        first, second = selected[:2], selected[2:]
        gamma = positions - lower
        difference = second - first
        percentiles = first + difference * gamma
        np.subtract(second, difference * (1 - gamma), out=percentiles,
                    where=gamma >= 0.5)
        dark, light = percentiles
    else:
        dark, light = np.percentile(crop, (1, 90))
    light = float(light)
    dark = float(dark)
    if light - dark < 40:
        return None
    height = crop.shape[0]
    band = crop[height // 5: height - height // 5]
    return (band < (light + dark) / 2).any(axis=0)


def _widest_blank(ink: np.ndarray, start: int, end: int) -> tuple[int, int] | None:
    best, run_start = None, None
    for column in range(start, end + 1):
        blank = column < end and not ink[column]
        if blank and run_start is None:
            run_start = column
        elif not blank and run_start is not None:
            if best is None or column - run_start > best[1] - best[0]:
                best = (run_start, column)
            run_start = None
    return best


def _extend(ink: np.ndarray, edge: int, limit: int, step: int, gap: int) -> int:
    column, blank = edge + step, 0
    while (column >= limit) if step < 0 else (column < limit):
        if ink[column]:
            edge, blank = column, 0
        else:
            blank += 1
            if blank >= gap:
                break
        column += step
    return edge


def snap_word_spans(crop: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ink = _ink_columns(crop)
    if ink is None or not spans:
        return spans
    width = ink.shape[0]
    reach = crop.shape[0]
    gap = max(3, int(round(crop.shape[0] * 0.12)))
    ink_positions = np.flatnonzero(ink)
    span_limits = [slice(x1, x2).indices(width)[:2] for x1, x2 in spans]
    starts = np.fromiter((item[0] for item in span_limits), dtype=np.intp,
                         count=len(span_limits))
    ends = np.fromiter((item[1] for item in span_limits), dtype=np.intp,
                       count=len(span_limits))
    first = np.searchsorted(ink_positions, starts)
    stop = np.searchsorted(ink_positions, ends)
    cores = [(int(x1 + ink_positions[left] - start),
              int(x1 + ink_positions[right - 1] - start))
             if right > left else None
             for (x1, _), (start, _), left, right
             in zip(spans, span_limits, first, stop)]
    limits = [[max(0, x1 - reach), min(width, x2 + reach)] for x1, x2 in spans]
    for index in range(len(spans) - 1):
        left, right = cores[index], cores[index + 1]
        if left is None or right is None:
            continue
        blank = _widest_blank(ink, left[1] + 1, right[0])
        if blank is None:
            split = ((left[1] + right[0] + 1) // 2,) * 2
        else:
            middle = (blank[0] + blank[1]) // 2
            split = (middle, middle) if blank[1] - blank[0] < 2 else (middle, middle + 1)
        limits[index][1] = min(limits[index][1], split[0])
        limits[index + 1][0] = max(limits[index + 1][0], split[1])
    snapped = []
    for (x1, x2), core, (low, high) in zip(spans, cores, limits):
        if core is None:
            snapped.append((x1, x2))
            continue
        left = max(low, _extend(ink, core[0], low, -1, gap) - 1)
        right = min(high, _extend(ink, core[1], high, 1, gap) + 2)
        snapped.append((left, max(left + 1, right)))
    return snapped


def _pitch_calibrate(lines) -> None:
    if len(lines) < 3:
        return
    ys = sorted(float(np.mean([point[1] for point in line.baseline])) for line in lines
                if line.baseline)
    if len(ys) < 2:
        return
    median_pitch = float(np.median(np.diff(ys)))
    for line in lines:
        asc = line.heights[0]
        if 0 < asc < 0.70 * median_pitch:
            scale = 0.70 * median_pitch / asc
            line.heights = (asc * scale, line.heights[1] * scale)


class LineRecognizer:
    def __init__(self, model_path: str | Path, vocab: list[str], threads: int = 1,
                 max_width: int = MAX_RECOGNIZER_WIDTH):
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=_session_options(threads),
            providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        self.image_input = inputs[0].name
        self.width_input = next((item.name for item in inputs if "width" in item.name.lower()), None)
        if self.width_input is None:
            raise ValueError("recognizer must expose a widths input")
        self.vocab = vocab
        self.max_width = int(max_width)
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.frame_stride = self._frame_stride()
        self.pad_multiple = 4

    def _frame_stride(self) -> int:
        width = 128
        feed = {self.image_input: np.zeros((1, 1, TARGET_HEIGHT, width), dtype=np.float32),
                self.width_input: np.asarray([width], dtype=np.int64)}
        outputs = self.session.run(None, feed)
        names = {name: value for name, value in zip(self.output_names, outputs)}
        logits = names.get("logits", outputs[0])
        if logits.ndim != 3 or logits.shape[1] <= 0:
            raise ValueError(f"recognizer must return [batch,time,class] logits, got {logits.shape}")
        if logits.shape[2] != len(self.vocab) + 1:
            raise ValueError(f"recognizer has {logits.shape[2]} classes for {len(self.vocab)} characters")
        return max(1, int(round(width / logits.shape[1])))

    @staticmethod
    def _decode(logits: np.ndarray, chars: list[str]) -> dict:
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        best_ids = probabilities.argmax(axis=-1)
        peak = probabilities.max(axis=-1)
        events, previous = [], 0
        for timestep, index in enumerate(best_ids.tolist()):
            index = int(index)
            if index and index != previous:
                events.append((chars[index - 1], timestep, float(peak[timestep])))
            previous = index
        text = "".join(char for char, _, _ in events)
        confidence = float(np.mean([prob for _, _, prob in events])) if events else 0.0
        words, current = [], []
        for char, timestep, probability in events:
            if char == " ":
                if current:
                    words.append(("".join(item[0] for item in current), current[0][1],
                                  timestep - 1, float(np.mean([item[2] for item in current]))))
                    current = []
            else:
                current.append((char, timestep, probability))
        if current:
            words.append(("".join(item[0] for item in current), current[0][1],
                          current[-1][1], float(np.mean([item[2] for item in current]))))
        return {"text": text, "confidence": confidence, "words": words}

    def _ranges(self, crop: np.ndarray) -> list[tuple[int, int, bool]]:
        width = crop.shape[1]
        ranges = []
        start = 0
        while width - start > self.max_width:
            target = start + self.max_width
            search_start = max(start + self.max_width // 2, target - 240)
            ink = np.mean(crop[:, search_start:target] < 220, axis=0)
            low = ink <= 0.04
            edges = np.flatnonzero(np.diff(np.pad(low.astype(np.int8), (1, 1))))
            min_gap = max(4, int(round(crop.shape[0] * 0.12)))
            gaps = [(search_start + left, search_start + right, right - left)
                    for left, right in zip(edges[::2], edges[1::2])
                    if right - left >= min_gap]
            if gaps:
                gap_start, gap_end, _ = min(gaps, key=lambda item: abs(
                    (item[0] + item[1]) / 2 - target))
                cut = (gap_start + gap_end) // 2
                separated = True
            else:
                cut = target
                separated = False
            ranges.append((start, cut, separated))
            start = cut
        ranges.append((start, width, False))
        return ranges

    def _infer(self, crop: np.ndarray) -> dict:
        width = crop.shape[1]
        padded_width = (width + self.pad_multiple - 1) // self.pad_multiple * self.pad_multiple
        image = np.zeros((1, 1, TARGET_HEIGHT, padded_width), dtype=np.float32)
        image[0, 0, :, :width] = crop.astype(np.float32) / 255.0
        outputs = self.session.run(None, {
            self.image_input: image,
            self.width_input: np.asarray([width], dtype=np.int64),
        })
        names = {name: value for name, value in zip(self.output_names, outputs)}
        logits = names.get("logits", outputs[0])[0]
        lengths = names.get("lengths")
        length = (int(lengths[0]) if lengths is not None else
                  (width + self.frame_stride - 1) // self.frame_stride)
        return self._decode(logits[:length], self.vocab)

    def _infer_wide(self, crop: np.ndarray) -> dict:
        ranges = self._ranges(crop)
        parts = [(start, end, separated, self._infer(crop[:, start:end]))
                 for start, end, separated in ranges]
        text = ""
        words = []
        confidences = []
        for index, (start, _, separated, result) in enumerate(parts):
            piece_text = result["text"]
            if index and text and piece_text:
                seam_separated = parts[index - 1][2]
                previous_text = parts[index - 1][3]["text"]
                needs_space = (seam_separated and not previous_text.endswith(" ")
                               and not piece_text.startswith(" "))
                if needs_space:
                    text += " "
            text += piece_text
            shift = start / self.frame_stride
            piece_words = [(word, first + shift, last + shift, confidence)
                           for word, first, last, confidence in result["words"]]
            if index and piece_words and words:
                seam_separated = parts[index - 1][2]
                previous_text = parts[index - 1][3]["text"]
                has_space = (seam_separated or previous_text.endswith(" ")
                             or piece_text.startswith(" "))
                if not has_space:
                    left = words.pop()
                    right = piece_words.pop(0)
                    size = len(left[0]) + len(right[0])
                    confidence = ((len(left[0]) * left[3] + len(right[0]) * right[3])
                                  / max(1, size))
                    words.append((left[0] + right[0], left[1], right[2], confidence))
            words.extend(piece_words)
            if piece_text:
                confidences.append((len(piece_text), result["confidence"]))
        confidence = (sum(size * value for size, value in confidences)
                      / sum(size for size, _ in confidences)) if confidences else 0.0
        return {"text": text, "confidence": float(confidence), "words": words}

    def run(self, crops: list[np.ndarray]) -> list[dict]:
        if not crops:
            return []
        return [self._infer(crop) if crop.shape[1] <= self.max_width
                else self._infer_wide(crop) for crop in crops]


class MicroTuzka:
    def __init__(self, det_path: str | Path, rec_path: str | Path,
                 vocab_path: str | Path, threads: int = 1,
                 alto_dpi: int = 0, alto_agency: str = "",
                 alto_language: str = "ces", alto_font_family: str = "Unknown",
                 alto_page_width_mm: float = 0.0):
        data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.vocab = list(data["characters"])
        if len(self.vocab) != 233:
            raise ValueError(f"MicroTuzka needs a 233-character vocabulary, found {len(self.vocab)}")
        self.layout = LayoutEngine(det_path, threads)
        self.recognizer = LineRecognizer(rec_path, self.vocab, threads)
        self.alto_dpi = int(alto_dpi)
        self.alto_page_width_mm = float(alto_page_width_mm)
        self.alto_agency = str(alto_agency)
        self.alto_language = str(alto_language)
        self.alto_font_family = str(alto_font_family)

    @staticmethod
    def _load(gray_or_path) -> tuple[np.ndarray, str]:
        if isinstance(gray_or_path, (str, Path)):
            path = Path(gray_or_path)
            encoded = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"could not decode image: {path}")
            if image.ndim == 3 and image.shape[2] in (2, 4):
                from .runtime import _composite_alpha
                image = _composite_alpha(image)
            if image.ndim == 3 and image.shape[2] == 1:
                image = image[:, :, 0]
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if image.dtype == np.uint16:
                image = (image >> 8).astype(np.uint8)
            elif image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            return image, path.name
        image = np.asarray(gray_or_path)
        if image.ndim == 3 and image.shape[2] in (2, 4):
            from .runtime import _composite_alpha
            image = _composite_alpha(image)
            if image.ndim == 3 and image.shape[2] == 1:
                image = image[:, :, 0]
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError(f"expected a grayscale or BGR page, got shape {image.shape}")
        if image.dtype == np.uint16:
            image = (image >> 8).astype(np.uint8)
        elif image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image, "page"

    @staticmethod
    def _rect(points: list, page_w: int, page_h: int) -> tuple[int, int, int, int]:
        if not points:
            return 0, 0, 0, 0
        xs, ys = [int(point[0]) for point in points], [int(point[1]) for point in points]
        left, top = max(0, min(xs)), max(0, min(ys))
        right, bottom = min(page_w, max(xs)), min(page_h, max(ys))
        return left, top, max(1, right - left), max(1, bottom - top)

    def process(self, gray_or_path, *, page_id: str | None = None,
                alto_profile: str = "ndk", alto_dpi: int | None = None,
                alto_page_width_mm: float | None = None,
                alto_agency: str | None = None, alto_language: str | None = None,
                alto_font_family: str | None = None,
                source_identifier: str | None = None,
                physical_img_nr: int | None = None,
                image_dpi: int | None = None) -> dict:
        page_image, detected_page_id = self._load(gray_or_path)
        page_id = Path(page_id).name if page_id else detected_page_id
        if image_dpi is None and isinstance(gray_or_path, (str, Path)):
            image_dpi = read_image_dpi(gray_or_path)
        gray = (page_image if page_image.ndim == 2 else
                cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY))
        page_h, page_w = gray.shape
        image_bgr = (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                     if page_image.ndim == 2 else page_image)
        regions, main_gray, _, main_scale = detect_layout(
            self.layout, page_image, page_gray=gray)
        line_refs, crops, matrices = [], [], []
        map_to_original = page_h / main_gray.shape[0]
        for region_index, region in enumerate(regions):
            _pitch_calibrate(region.lines)
            for line_index, line in enumerate(region.lines):
                crop, matrix = extract_crop(image_bgr, line.baseline, line.heights[0],
                                            line.heights[1], scale=map_to_original)
                if crop is None:
                    continue
                if getattr(line, "large", False):
                    crop, matrix = stretch_crop(crop, matrix)
                line_refs.append((region_index, line_index, line))
                crops.append(crop)
                matrices.append(matrix)
        recognized = self.recognizer.run(crops)
        blocks = [{"polygon": [[int(round(x * map_to_original)),
                                int(round(y * map_to_original))]
                               for x, y in region.polygon], "lines": []}
                  for region in regions]
        for (region_index, _, line), crop, matrix, result in zip(
                line_refs, crops, matrices, recognized):
            text = result["text"]
            words = []
            stride = self.recognizer.frame_stride
            spans = [(min(int(round(start_t * stride)), crop.shape[1] - 1),
                      min(int(round((end_t + 1) * stride)), crop.shape[1]))
                     for _, start_t, end_t, _ in result["words"]]
            spans = snap_word_spans(crop, spans)
            for (word_text, _, _, word_conf), (x1, x2) in zip(result["words"], spans):
                left, top, width, height = bbox_from_quad(
                    x1, 0, x2, TARGET_HEIGHT, matrix)
                left, top = max(0, left), max(0, top)
                width, height = min(page_w - left, width), min(page_h - top, height)
                if width > 0 and height > 0:
                    words.append({"text": word_text, "hpos": left, "vpos": top,
                                  "width": width, "height": height,
                                  "conf": float(word_conf)})
            if not text.strip():
                continue
            polygon = [[int(round(x * map_to_original)), int(round(y * map_to_original))]
                       for x, y in line.polygon]
            baseline = [[int(round(x * map_to_original)), int(round(y * map_to_original))]
                        for x, y in line.baseline]
            hpos, vpos, width, height = self._rect(polygon, page_w, page_h)
            blocks[region_index]["lines"].append({
                "hpos": hpos, "vpos": vpos, "width": width, "height": height,
                "transcription": text, "baseline": baseline, "polygon": polygon,
                "conf": float(result["confidence"]), "words": words,
                "large": bool(getattr(line, "large", False)),
            })

        for block in blocks:
            for line in block["lines"]:
                line["words"] = [word for word in line["words"] if word["text"]]
        blocks = [block for block in blocks if block["lines"]]
        text = "\n\n".join("\n".join(line["transcription"] for line in block["lines"])
                           for block in blocks).rstrip() + "\n"
        alto_blocks = [{"polygon": block["polygon"], "lines": [
            {"hpos": line["hpos"], "vpos": line["vpos"], "width": line["width"],
             "height": line["height"], "conf": line["conf"], "words": line["words"]}
            for line in block["lines"]]} for block in blocks]
        lines = [line for block in blocks for line in block["lines"]]
        configured_dpi = self.alto_dpi if alto_dpi is None else alto_dpi
        page_width_mm = (self.alto_page_width_mm if alto_page_width_mm is None
                         else alto_page_width_mm)
        dpi = resolve_alto_dpi(configured_dpi, image_dpi, page_w, page_width_mm)
        language = self.alto_language if alto_language is None else alto_language
        alto = build_alto(
            page_id, page_h, page_w, alto_blocks,
            software_name=self.recognizer.model_path.name,
            layout_name=self.layout.model_path.name,
            profile=alto_profile, source_file=page_id,
            source_identifier=source_identifier,
            physical_img_nr=physical_img_nr,
            layout_scale=main_scale,
            agency=self.alto_agency if alto_agency is None else alto_agency,
            language=language,
            dpi=dpi,
            font_family=(self.alto_font_family if alto_font_family is None
                         else alto_font_family),
            page_confidence=(float(np.mean([line["conf"] for line in lines])
                                    if lines else 0.0)))
        return {"page_id": page_id, "width": page_w, "height": page_h,
                "text": text, "blocks": blocks, "alto": alto,
                "meta": {"recognizer": self.recognizer.model_path.name,
                         "detector": self.layout.model_path.name,
                         "language": language}}
