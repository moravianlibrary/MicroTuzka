from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from microtuzka.large_text import END_PAD, STRETCH
from microtuzka.pipeline import TARGET_HEIGHT
from .backend import ArrayBackend
from .ops import to_bgr
from .shared import BundleRef, SharedBundleOwner


@dataclass
class CropBatch:
    images: object
    widths: np.ndarray
    matrices: list[np.ndarray]
    request_indices: list[int]
    resources: list[object] = field(default_factory=list)

    def crop(self, index: int):
        width = int(self.widths[index])
        return self.images[index, :, :width]


def crop_geometry(baseline: list, asc: float, desc: float, scale: float = 1.0,
                  endpoint_ext: float = 0.0):
    if baseline is None or not baseline:
        return None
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
    raw_h = int(round(total_h))
    raw_w = int(round(line_w + 2 * endpoint_ext * total_h))
    dst = np.asarray([[0, 0], [raw_w, 0], [raw_w, raw_h], [0, raw_h]],
                     dtype=np.float32)
    source_from_crop = cv2.getPerspectiveTransform(dst, src)
    source_to_crop = cv2.getPerspectiveTransform(src, dst)
    resize_scale = TARGET_HEIGHT / raw_h
    out_w = max(1, int(raw_w * resize_scale))
    resize_inverse = np.asarray([[1 / resize_scale, 0, 0],
                                 [0, 1 / resize_scale, 0], [0, 0, 1]], dtype=np.float64)
    return {
        "raw_h": raw_h,
        "raw_w": raw_w,
        "out_w": out_w,
        "source_from_crop": source_from_crop,
        "matrix": source_from_crop @ resize_inverse,
        "source_to_crop": source_to_crop,
        "warp_matrix": cv2.invert(source_to_crop)[1],
    }


def _area_table(sizes: list[int], output_sizes: list[int], max_output_size: int):
    taps = max(max(1, int(np.ceil(size / output_size)) + 1)
               for size, output_size in zip(sizes, output_sizes))
    indices = np.zeros((len(sizes), max_output_size, taps), dtype=np.int32)
    weights = np.zeros((len(sizes), max_output_size, taps), dtype=np.float32)
    for line_index, (source_size, output_size) in enumerate(zip(sizes, output_sizes)):
        inv_scale = float(output_size) / source_size
        scale = 1.0 / inv_scale
        for target_index in range(output_size):
            start = target_index * scale
            end = start + scale
            cell_width = min(scale, source_size - start)
            first = int(np.ceil(start))
            last = min(int(np.floor(end)), source_size - 1)
            first = min(first, last)
            tap = 0
            if first - start > 1e-3:
                indices[line_index, target_index, tap] = first - 1
                weights[line_index, target_index, tap] = np.float32(
                    (first - start) / cell_width)
                tap += 1
            for source_index in range(first, last):
                indices[line_index, target_index, tap] = source_index
                weights[line_index, target_index, tap] = np.float32(1.0 / cell_width)
                tap += 1
            if end - last > 1e-3:
                indices[line_index, target_index, tap] = last
                weights[line_index, target_index, tap] = np.float32(
                    min(min(end - last, 1.0), cell_width) / cell_width)
                tap += 1
    return indices, weights


def _area_fallback_table(sizes: list[int], output_sizes: list[int],
                         max_output_size: int):
    indices = np.zeros((len(sizes), max_output_size, 2), dtype=np.int32)
    weights = np.zeros((len(sizes), max_output_size, 2), dtype=np.int16)
    for line_index, (source_size, output_size) in enumerate(zip(sizes, output_sizes)):
        inv_scale = float(output_size) / source_size
        scale = 1.0 / inv_scale
        for target_index in range(output_size):
            source_index = int(np.floor(target_index * scale))
            fraction = np.float32((target_index + 1) - (source_index + 1) * inv_scale)
            fraction = np.float32(0.0 if fraction <= 0 else fraction - np.floor(fraction))
            if source_index >= source_size - 1:
                source_index = source_size - 1
                fraction = np.float32(0.0)
            indices[line_index, target_index, 0] = source_index
            indices[line_index, target_index, 1] = min(source_index + 1, source_size - 1)
            weights[line_index, target_index, 0] = int(np.rint(np.float32(1.0 - fraction) * 2048.0))
            weights[line_index, target_index, 1] = int(np.rint(fraction * 2048.0))
    return indices, weights


def _linear_table(source_size: int, output_size: int):
    indices = np.zeros((output_size, 2), dtype=np.int32)
    weights = np.zeros((output_size, 2), dtype=np.int16)
    inv_scale = float(output_size) / source_size
    scale = 1.0 / inv_scale
    for target_index in range(output_size):
        coordinate = np.float32((target_index + 0.5) * scale - 0.5)
        source_index = int(np.floor(coordinate))
        fraction = np.float32(coordinate - source_index)
        if source_index < 0:
            source_index, fraction = 0, np.float32(0.0)
        elif source_index >= source_size - 1:
            source_index, fraction = source_size - 1, np.float32(0.0)
        indices[target_index] = (source_index, min(source_index + 1, source_size - 1))
        weights[target_index, 0] = int(np.rint(np.float32(1.0 - fraction) * 2048.0))
        weights[target_index, 1] = int(np.rint(fraction * 2048.0))
    return indices, weights


def _resize_linear_gray(image, output_width: int, xp):
    height, source_width = map(int, image.shape)
    x_index, x_weight = _linear_table(source_width, output_width)
    y_index, y_weight = _linear_table(height, height)
    x_index, x_weight = xp.asarray(x_index), xp.asarray(x_weight)
    y_index, y_weight = xp.asarray(y_index), xp.asarray(y_weight)
    source = xp.asarray(image, dtype=xp.uint8)
    output_x = xp.zeros((height, output_width), dtype=xp.int32)
    for tap in range(2):
        output_x += (xp.take(source, x_index[:, tap], axis=1).astype(xp.int32) *
                     x_weight[None, :, tap].astype(xp.int32))
    output_y = xp.zeros((height, output_width), dtype=xp.int32)
    for tap in range(2):
        samples = xp.take(output_x, y_index[:, tap], axis=0)
        output_y += ((samples >> 4) * y_weight[:, tap, None].astype(xp.int32)) >> 16
    return ((output_y + 2) >> 2).clip(0, 255).astype(xp.uint8)


def _warp_batch(source, items: list[dict], xp):
    count = len(items)
    heights = [int(item["raw_h"]) for item in items]
    widths = [int(item["raw_w"]) for item in items]
    max_height, max_width = max(heights), max(widths)
    matrices = xp.asarray(np.stack([item["warp_matrix"] for item in items]), dtype=xp.float64)
    ys = xp.arange(max_height, dtype=xp.float64)[None, :, None]
    xs = xp.arange(max_width, dtype=xp.float64)[None, None, :]
    x0 = matrices[:, 0, 0, None, None] * xs + matrices[:, 0, 1, None, None] * ys + matrices[:, 0, 2, None, None]
    y0 = matrices[:, 1, 0, None, None] * xs + matrices[:, 1, 1, None, None] * ys + matrices[:, 1, 2, None, None]
    den = matrices[:, 2, 0, None, None] * xs + matrices[:, 2, 1, None, None] * ys + matrices[:, 2, 2, None, None]
    sx = x0 / den
    sy = y0 / den
    qx = xp.rint(sx * 32.0).astype(xp.int64)
    qy = xp.rint(sy * 32.0).astype(xp.int64)
    ix0 = xp.floor_divide(qx, 32)
    iy0 = xp.floor_divide(qy, 32)
    fx = qx - ix0 * 32
    fy = qy - iy0 * 32
    ix1 = ix0 + 1
    iy1 = iy0 + 1
    source_height, source_width = map(int, source.shape[:2])
    ix0 = ix0.clip(0, source_width - 1)
    ix1 = ix1.clip(0, source_width - 1)
    iy0 = iy0.clip(0, source_height - 1)
    iy1 = iy1.clip(0, source_height - 1)
    weights = ((32 - fx) * (32 - fy) * 32,
               fx * (32 - fy) * 32,
               (32 - fx) * fy * 32,
               fx * fy * 32)
    flat = source.reshape(-1, 3).astype(xp.int32)
    offsets = (iy0 * source_width + ix0, iy0 * source_width + ix1,
               iy1 * source_width + ix0, iy1 * source_width + ix1)
    acc = xp.zeros((count, max_height, max_width, 3), dtype=xp.int32)
    for offset, weight in zip(offsets, weights):
        acc += flat[offset] * weight[..., None].astype(xp.int32)
    warped = ((acc + 16384) >> 15).clip(0, 255).astype(xp.uint8)
    valid = ((xp.arange(max_height)[None, :, None] < xp.asarray(heights)[:, None, None]) &
             (xp.arange(max_width)[None, None, :] < xp.asarray(widths)[:, None, None]))
    return xp.where(valid[:, :, :, None], warped, xp.uint8(255))


def _resize_area_batch(raw, items: list[dict], widths: np.ndarray, xp):
    count = len(items)
    raw_heights = [int(item["raw_h"]) for item in items]
    raw_widths = [int(item["raw_w"]) for item in items]
    max_width = int(widths.max())
    area_x_index, area_x_weight = _area_table(raw_widths, widths.tolist(), max_width)
    area_y_index, area_y_weight = _area_table(raw_heights, [TARGET_HEIGHT] * count,
                                               TARGET_HEIGHT)
    fallback = np.asarray([(h < TARGET_HEIGHT) or (w < int(out_w))
                           for h, w, out_w in zip(raw_heights, raw_widths, widths)],
                          dtype=bool)
    if fallback.any():
        fb_x_index, fb_x_weight = _area_fallback_table(raw_widths, widths.tolist(), max_width)
        fb_y_index, fb_y_weight = _area_fallback_table(
            raw_heights, [TARGET_HEIGHT] * count, TARGET_HEIGHT)
        fb_x_index = xp.asarray(fb_x_index)
        fb_x_weight = xp.asarray(fb_x_weight)
        fb_y_index = xp.asarray(fb_y_index)
        fb_y_weight = xp.asarray(fb_y_weight)
        output_x_fb = xp.zeros((count, raw.shape[1], max_width, 3), dtype=xp.int32)
        for tap in range(2):
            index = xp.broadcast_to(fb_x_index[:, None, :, tap, None],
                                    (count, raw.shape[1], max_width, 1))
            samples = xp.take_along_axis(raw, index, axis=2).astype(xp.int32)
            output_x_fb += samples * fb_x_weight[:, None, :, tap, None].astype(xp.int32)
        output_y_fb = xp.zeros((count, TARGET_HEIGHT, max_width, 3), dtype=xp.int32)
        for tap in range(2):
            index = xp.broadcast_to(fb_y_index[:, :, tap, None, None],
                                    (count, TARGET_HEIGHT, max_width, 3))
            samples = xp.take_along_axis(output_x_fb, index, axis=1)
            beta = fb_y_weight[:, :, tap, None, None].astype(xp.int32)
            output_y_fb += ((samples >> 4) * beta) >> 16
        
        
        resized_fb = ((output_y_fb + 2) >> 2).clip(0, 255).astype(xp.uint8)
        if fallback.all():
            valid = xp.arange(max_width)[None, None, :] < xp.asarray(widths)[:, None, None]
            return xp.where(valid[:, :, :, None], resized_fb, xp.uint8(255))
    else:
        resized_fb = None
    x_index = xp.asarray(area_x_index)
    x_weight = xp.asarray(area_x_weight)
    y_index = xp.asarray(area_y_index)
    y_weight = xp.asarray(area_y_weight)
    output_x = xp.zeros((count, raw.shape[1], max_width, 3), dtype=xp.float32)
    for tap in range(x_index.shape[2]):
        index = xp.broadcast_to(x_index[:, None, :, tap, None],
                                (count, raw.shape[1], max_width, 1))
        samples = xp.take_along_axis(raw, index, axis=2).astype(xp.float32)
        output_x += samples * x_weight[:, None, :, tap, None]
    output_y = xp.zeros((count, TARGET_HEIGHT, max_width, 3), dtype=xp.float32)
    for tap in range(y_index.shape[2]):
        index = xp.broadcast_to(y_index[:, :, tap, None, None],
                                (count, TARGET_HEIGHT, max_width, 3))
        samples = xp.take_along_axis(output_x, index, axis=1)
        output_y += samples * y_weight[:, :, tap, None, None]
    rounded = xp.rint(output_y).clip(0, 255).astype(xp.uint8)
    fast_two_x = np.asarray([(height == 2 * TARGET_HEIGHT and width == 2 * int(out_width))
                             for height, width, out_width in
                             zip(raw_heights, raw_widths, widths)], dtype=bool)
    if fast_two_x.any():
        rounded = rounded.copy()
        for line_index in np.flatnonzero(fast_two_x):
            line_width = int(widths[line_index])
            block = raw[line_index, :2 * TARGET_HEIGHT, :2 * line_width, :].astype(xp.int32)
            block = block.reshape(TARGET_HEIGHT, 2, line_width, 2, 3)
            fast_output = ((block.sum(axis=(1, 3)) + 2) >> 2).astype(xp.uint8)
            rounded[line_index, :, :line_width] = fast_output
    if fallback.any():
        rounded = xp.where(xp.asarray(fallback)[:, None, None, None], resized_fb, rounded)
    valid = xp.arange(max_width)[None, None, :] < xp.asarray(widths)[:, None, None]
    return xp.where(valid[:, :, :, None], rounded, xp.uint8(255))


def _gray_fixedpoint(bgr, xp):
    value = bgr.astype(xp.uint32)
    return ((value[:, :, :, 0] * 3735 + value[:, :, :, 1] * 19235 +
             value[:, :, :, 2] * 9798 + 16384) >> 15).astype(xp.uint8)


class GpuCropper:
    def __init__(self, backend: ArrayBackend):
        self.backend = backend

    def crop_page(self, image_bgr, requests: list[dict], endpoint_ext: float = 0.0
                  ) -> CropBatch:
        xp = self.backend.xp
        if not requests:
            return CropBatch(xp.empty((0, TARGET_HEIGHT, 0), dtype=xp.uint8),
                             np.zeros(0, dtype=np.int32), [], [])
        prepared, prepared_requests, prepared_indices = [], [], []
        for request_index, request in enumerate(requests):
            geometry = crop_geometry(request["baseline"], request["asc"], request["desc"],
                                     request.get("scale", 1.0), endpoint_ext)
            if geometry is not None and geometry["raw_h"] >= 2 and geometry["raw_w"] >= 2:
                prepared.append(geometry)
                prepared_requests.append(request)
                prepared_indices.append(request_index)
        if not prepared:
            return CropBatch(xp.empty((0, TARGET_HEIGHT, 0), dtype=xp.uint8),
                             np.zeros(0, dtype=np.int32), [], [])
        widths = np.asarray([item["out_w"] for item in prepared], dtype=np.int32)
        matrices = [item["matrix"] for item in prepared]
        source = xp.ascontiguousarray(xp.asarray(to_bgr(image_bgr), dtype=xp.uint8))
        if self.backend.is_cuda:
            from .cvcrop import crop_lines
            gray = crop_lines(xp, source, prepared, widths)
        else:
            raw = _warp_batch(source, prepared, xp)
            gray = _gray_fixedpoint(_resize_area_batch(raw, prepared, widths, xp), xp)
        output_widths, output_matrices, output_crops, output_indices = [], [], [], []
        for index, request in enumerate(prepared_requests):
            crop = gray[index, :, :int(widths[index])]
            matrix = matrices[index]
            if request.get("large", False):
                crop, matrix = self._stretch(crop, matrix)
            output_crops.append(crop)
            output_widths.append(int(crop.shape[1]))
            output_matrices.append(matrix)
            output_indices.append(prepared_indices[index])
        max_width = max(output_widths)
        padded = xp.full((len(output_crops), TARGET_HEIGHT, max_width), 255,
                         dtype=xp.uint8)
        for index, crop in enumerate(output_crops):
            padded[index, :, :crop.shape[1]] = crop
        return CropBatch(padded, np.asarray(output_widths, dtype=np.int32),
                         output_matrices, output_indices)

    def crop_prepared(self, image_bgr, prepared: dict) -> CropBatch:
        geometries = prepared["geometries"]
        widths = np.asarray(prepared["widths"], dtype=np.int32)
        if not geometries:
            return CropBatch(self.backend.xp.empty((0, TARGET_HEIGHT, 0),
                                                    dtype=self.backend.xp.uint8),
                             np.zeros(0, dtype=np.int32), [], [])
        from .cvcrop import CropPlan

        bundle = SharedBundleOwner.adopt(prepared["plan_ref"])
        arrays = bundle.arrays
        plan_arrays = {key.removeprefix("plan_"): value for key, value in arrays.items()}
        plan = CropPlan.from_arrays(plan_arrays, prepared["plan_count"],
                                    prepared["plan_max_w"])
        source = self.backend.xp.ascontiguousarray(
            self.backend.xp.asarray(to_bgr(image_bgr), dtype=self.backend.xp.uint8))
        if self.backend.is_cuda:
            from .cvcrop import crop_lines
            gray = crop_lines(self.backend.xp, source, geometries, widths, plan=plan)
        else:
            raw = _warp_batch(source, geometries, self.backend.xp)
            gray = _gray_fixedpoint(
                _resize_area_batch(raw, geometries, widths, self.backend.xp),
                self.backend.xp)
        output_widths, output_matrices, output_crops, output_indices = [], [], [], []
        for index, geometry in enumerate(geometries):
            crop = gray[index, :, :int(widths[index])]
            matrix = geometry["matrix"]
            if geometry.get("large", False):
                crop, matrix = self._stretch(crop, matrix)
            output_crops.append(crop)
            output_widths.append(int(crop.shape[1]))
            output_matrices.append(matrix)
            output_indices.append(int(geometry["request_index"]))
        max_width = max(output_widths)
        padded = self.backend.xp.full((len(output_crops), TARGET_HEIGHT, max_width), 255,
                                      dtype=self.backend.xp.uint8)
        for index, crop in enumerate(output_crops):
            padded[index, :, :crop.shape[1]] = crop
        return CropBatch(padded, np.asarray(output_widths, dtype=np.int32),
                         output_matrices, output_indices, [bundle])

    def _stretch(self, crop, matrix):
        xp = self.backend.xp
        width = max(1, int(round(crop.shape[1] * STRETCH)))
        factor = width / crop.shape[1]
        resized = _resize_linear_gray(crop, width, xp)
        pad = int(round(END_PAD * resized.shape[0]))
        background = xp.percentile(resized, 95).astype(xp.uint8)
        expanded = xp.broadcast_to(background, (TARGET_HEIGHT, width + 2 * pad)).copy()
        expanded[:, pad:pad + width] = resized
        shift = np.asarray([[1.0, 0.0, -pad], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        inverse_stretch = np.diag([1.0 / factor, 1.0, 1.0])
        return expanded, matrix @ inverse_stretch @ shift
