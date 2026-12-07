from __future__ import annotations

import cv2
import numpy as np

from .postprocess import (Region, TextLine, _assemble_regions,
                          _baseline_to_polygon_normal, _cluster_regions,
                          _merge_line_fragments, _region_hull,
                          order_page_regions)


CORE_THRESHOLD = 0.5
CORE_SHRINK_FRACTION = 0.15
GUTTER_MAX_CROSSING = 0.85


def _component_tracks(component_shape: tuple[int, int], ys: np.ndarray, xs: np.ndarray,
                      to_base: np.ndarray, x0: int, y0: int,
                      expected_line_height: float = 12.0):
    height, width = component_shape
    predicted_base_y = ys.astype(np.float32) + to_base[ys, xs]
    vote_y = np.rint(predicted_base_y).astype(np.int32)
    pad = max(int(np.ceil(0.4 * expected_line_height)), height)
    vote_origin_y = y0 - pad
    vote_height = height + 2 * pad
    valid = ((vote_y >= vote_origin_y) & (vote_y < vote_origin_y + vote_height) &
             (xs >= x0) & (xs < x0 + width))
    if vote_y.size and valid.all():






        if int(vote_y.max() - vote_y.min()) <= 3:
            return predicted_base_y, [None]
        x_offsets = xs - x0
        min_y = np.full(width, np.iinfo(np.int32).max, dtype=np.int32)
        max_y = np.full(width, np.iinfo(np.int32).min, dtype=np.int32)
        np.minimum.at(min_y, x_offsets, vote_y)
        np.maximum.at(max_y, x_offsets, vote_y)
        occupied = min_y <= max_y
        spans = max_y - min_y
        if (occupied.all() and np.all(spans <= 3) and
                np.all(np.maximum(min_y[1:] - max_y[:-1],
                                  min_y[:-1] - max_y[1:]) <= 3)):
            return predicted_base_y, [None]
    votes = np.zeros((vote_height, width), dtype=np.uint8)



    votes[vote_y[valid] - vote_origin_y, xs[valid] - x0] = 1
    cv2.dilate(votes, np.ones((3, 1), np.uint8), dst=votes)
    count, labels, _, _ = cv2.connectedComponentsWithStats(
        votes, connectivity=8)
    pixel_labels = np.zeros(xs.shape, dtype=np.int32)
    py0 = np.clip(vote_y - vote_origin_y, 0, vote_height - 1)
    px0 = np.clip(xs - x0, 0, width - 1)
    pixel_labels[valid] = labels[py0[valid], px0[valid]]
    groups = []
    if count == 2:
        selected = np.flatnonzero(pixel_labels == 1)
        if selected.size >= 6:
            groups.append(selected)
    else:
        sizes = np.bincount(pixel_labels, minlength=count)
        order = np.argsort(pixel_labels, kind="stable")
        offsets = np.empty(count + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])
        groups = [order[offsets[label]:offsets[label + 1]]
                  for label in range(1, count) if sizes[label] >= 6]
    return predicted_base_y, groups


def _page_gutters(maps: np.ndarray, page_gray: np.ndarray,
                  line_height: float, allow_weak_seams: bool = False
                  ) -> tuple[list[tuple[float, float, float]], np.ndarray | None]:
    if page_gray is None:
        return [], None
    gray = np.asarray(page_gray)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.shape != maps.shape[:2]:
        return [], None
    gray = np.clip(gray, 0, 255).astype(np.uint8, copy=False)
    threshold, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    height, width = gray.shape
    x0, x1 = max(1, int(0.04 * width)), min(width - 1, int(0.96 * width))
    y0, y1 = max(0, int(0.04 * height)), min(height, int(0.96 * height))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return [], ink

    min_separation = max(int(round(3.0 * line_height)), int(round(0.035 * width)))
    cluster_radius = max(2, int(round(0.3 * line_height)))
    candidates: list[tuple[float, float, str, float, float]] = []
    separator = np.clip(maps[:, :, 4], 0.0, 1.0)
    sep_profile = separator[y0:y1, x0:x1].mean(axis=0)
    smooth_size = max(3, int(round(0.2 * line_height)) | 1)
    sep_smooth = cv2.blur(sep_profile[None, :].astype(np.float32),
                          (smooth_size, 1))[0]
    local_size = max(3, int(round(0.6 * line_height)) | 1)
    local_max = cv2.dilate(sep_smooth[None, :],
                           np.ones((1, local_size), dtype=np.uint8))[0]
    sep_threshold = max(0.12, float(np.percentile(sep_smooth, 90)) * 0.5)
    peak_x = np.flatnonzero((sep_smooth >= local_max - 1e-6) &
                            (sep_smooth >= sep_threshold)) + x0
    for cluster in np.split(peak_x, np.flatnonzero(np.diff(peak_x) > cluster_radius) + 1):
        if cluster.size:
            at = cluster - x0
            index = int(at[np.argmax(sep_smooth[at])])
            center = float(index + x0)
            candidates.append((center, float(sep_smooth[index]), "map",
                               center - 1.0, center + 2.0))

    gray_profile = ink[y0:y1, x0:x1].mean(axis=0)
    gray_smooth = cv2.blur(gray_profile[None, :].astype(np.float32),
                           (max(3, int(round(0.35 * line_height)) | 1), 1))[0]
    reference = float(np.percentile(gray_smooth, 70))
    low = gray_smooth < max(0.003, 0.45 * reference)
    min_gap = max(3, int(round(0.15 * line_height)))
    max_gap = max(min_gap, int(round(8.0 * line_height)))
    starts = np.flatnonzero(low & ~np.r_[False, low[:-1]])
    ends = np.flatnonzero(low & ~np.r_[low[1:], False]) + 1
    for start, end in zip(starts, ends):
        if min_gap <= end - start <= max_gap:
            center = x0 + 0.5 * (start + end)
            candidates.append((float(center),
                               float(reference - gray_smooth[start:end].mean()),
                               "gray", float(x0 + start), float(x0 + end)))

    if not candidates:
        return [], ink
    candidates.sort()
    grouped: list[list[tuple[float, float, str, float, float]]] = []
    for item in candidates:
        if grouped and item[0] - grouped[-1][-1][0] <= cluster_radius:
            grouped[-1].append(item)
        else:
            grouped.append([item])
    compact = []
    for group in grouped:
        if allow_weak_seams:
            gray_gaps = [item for item in group if item[2] == "gray"]
            compact.append(max(gray_gaps, key=lambda item: item[1]) if gray_gaps else
                           max(group, key=lambda item: item[1]))
            continue
        map_peaks = [item for item in group if item[2] == "map"]
        gray_gaps = [item for item in group if item[2] == "gray"]




        if not map_peaks or not gray_gaps:
            continue
        map_peak = max(map_peaks, key=lambda item: item[1])
        gray_gap = max(gray_gaps, key=lambda item: item[1])
        if (abs(map_peak[0] - gray_gap[0]) > cluster_radius or
                not (0.10 * width <= gray_gap[0] <= 0.90 * width)):
            continue
        min_supported_gap = max(3, int(round(
            (0.15 if map_peak[1] >= 0.45 else 0.25) * line_height)))
        if gray_gap[4] - gray_gap[3] < min_supported_gap:
            continue
        compact.append(gray_gap)
    compact.sort(key=lambda item: item[1], reverse=True)
    selected: list[tuple[float, float, str, float, float]] = []
    for item in compact:
        if all(abs(item[0] - old[0]) >= min_separation for old in selected):
            selected.append(item)
    core = maps[:, :, 0] > CORE_THRESHOLD
    reach = max(1, int(round(line_height)))
    kept = []
    for item in selected:
        left = max(0, int(item[3]) - 1)
        right = min(width - 1, int(item[4]) + 1)
        flanked = (core[:, max(0, left - reach):left].any(axis=1) &
                   core[:, right + 1:right + 1 + reach].any(axis=1))
        crossing = core[:, left:right + 1].all(axis=1) & flanked
        if crossing.sum() <= GUTTER_MAX_CROSSING * flanked.sum():
            kept.append(item)
    return sorted([(item[0], item[3], item[4]) for item in kept]), ink


def core_gutter_centers(maps: np.ndarray, page_gray: np.ndarray = None) -> list[float]:
    values = np.asarray(maps, dtype=np.float32)
    core = values[:, :, 0] > CORE_THRESHOLD
    heights = values[:, :, 2][core] + values[:, :, 3][core]
    line_height = float(np.median(heights[heights > 0])) if np.any(heights > 0) else 12.0
    multi_column = len(_map_column_centers(values, max(2.0, line_height))) >= 2
    centers, _ = _page_gutters(values, page_gray, max(2.0, line_height),
                               allow_weak_seams=multi_column)
    return [cut[0] for cut in centers]


def _map_column_centers(maps: np.ndarray, line_height: float) -> list[float]:
    height, width = maps.shape[:2]
    x0, x1 = max(1, int(0.04 * width)), min(width - 1, int(0.96 * width))
    y0, y1 = max(0, int(0.04 * height)), min(height, int(0.96 * height))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    profile = np.clip(maps[:, :, 4], 0.0, 1.0)[y0:y1, x0:x1].mean(axis=0)
    smooth_size = max(3, int(round(0.2 * line_height)) | 1)
    smooth = cv2.blur(profile[None, :].astype(np.float32), (smooth_size, 1))[0]
    local_size = max(3, int(round(0.6 * line_height)) | 1)
    local_max = cv2.dilate(smooth[None, :],
                           np.ones((1, local_size), dtype=np.uint8))[0]
    threshold = max(0.12, float(np.percentile(smooth, 90)) * 0.5)
    peaks = np.flatnonzero((smooth >= local_max - 1e-6) & (smooth >= threshold)) + x0
    radius = max(3, int(round(0.5 * line_height)))
    centers = []
    for cluster in np.split(peaks, np.flatnonzero(np.diff(peaks) > radius) + 1):
        if not cluster.size:
            continue
        local = cluster - x0
        index = int(local[np.argmax(smooth[local])])
        center = float(index + x0)
        strength = float(smooth[index])
        if (0.10 * width <= center <= 0.90 * width and strength >= 0.20):
            centers.append(center)
    return centers


def _baseline_y_at(xs: np.ndarray, ys: np.ndarray, x: float) -> float:
    baseline = _resample_predicted_baseline(xs, ys)
    if baseline is None:
        return float(np.median(ys))
    bx = np.asarray([point[0] for point in baseline], dtype=np.float32)
    by = np.asarray([point[1] for point in baseline], dtype=np.float32)
    return float(np.interp(x, bx, by))


def _local_gap_center(ink: np.ndarray, gy0: int, gy1: int, center: float,
                      line_height: float) -> float | None:
    radius = max(4, int(round(0.8 * line_height)))
    x0 = max(0, int(round(center)) - radius)
    x1 = min(ink.shape[1], int(round(center)) + radius + 1)
    if x1 - x0 < 3:
        return None
    blank = ink[gy0:gy1, x0:x1].mean(axis=0) <= 0.04
    min_run = max(3, int(0.2 * line_height))
    starts = np.flatnonzero(blank & ~np.r_[False, blank[:-1]])
    ends = np.flatnonzero(blank & ~np.r_[blank[1:], False]) + 1
    runs = [(x0 + 0.5 * (start + end), end - start)
            for start, end in zip(starts, ends) if end - start >= min_run]
    if not runs:
        return None
    return float(min(runs, key=lambda run: (abs(run[0] - center), -run[1]))[0])


def _split_track(track_x: np.ndarray, track_y: np.ndarray, asc: float, desc: float,
                 cuts: list[float], ink: np.ndarray | None
                 ) -> list[tuple[np.ndarray, float, float]]:
    line_height = max(2.0, asc + desc)
    margin = max(3, int(round(0.3 * line_height)))
    min_width = max(6.0, 0.7 * line_height)
    groups = [(np.ones(track_x.shape, dtype=bool), 0.0, float("inf"))]
    if ink is None:
        return [(mask, low, high) for mask, low, high in groups]
    for center, gap_start, gap_end in cuts:
        next_groups = []
        for mask, low, high in groups:
            xs = track_x[mask]
            ys = track_y[mask]
            if not xs.size or not (float(xs.min()) < center - margin and
                                   float(xs.max()) > center + margin):
                next_groups.append((mask, low, high))
                continue
            line_y = _baseline_y_at(xs, ys, center)
            gx0 = max(0, int(np.floor(gap_start)))
            gx1 = min(ink.shape[1], int(np.ceil(gap_end)))
            gy0 = max(0, int(np.floor(line_y - 0.65 * asc)))
            gy1 = min(ink.shape[0], int(np.ceil(line_y + 0.65 * desc)) + 1)
            if gx1 <= gx0 or gy1 <= gy0:
                next_groups.append((mask, low, high))
                continue
            if float(ink[gy0:gy1, gx0:gx1].mean()) > 0.04:



                local_center = _local_gap_center(ink, gy0, gy1, center, line_height)
                if local_center is None:
                    next_groups.append((mask, low, high))
                    continue
                center = local_center
                if not (float(xs.min()) < center - margin and
                        float(xs.max()) > center + margin):
                    next_groups.append((mask, low, high))
                    continue
            left = mask & (track_x <= center - margin)
            right = mask & (track_x >= center + margin)
            left_width = float(track_x[left].max() - track_x[left].min()) if left.any() else 0.0
            right_width = float(track_x[right].max() - track_x[right].min()) if right.any() else 0.0
            if (int(left.sum()) < 6 or int(right.sum()) < 6 or
                    left_width < min_width or right_width < min_width):
                next_groups.append((mask, low, high))
                continue
            next_groups.extend(((left, low, min(high, center - 0.15 * line_height)),
                                (right, max(low, center + 0.15 * line_height), high)))
        groups = next_groups
    return groups


def _split_regions_at_gutters(regions: list[Region], cuts: list[float],
                              page_width: int) -> list[Region]:
    if not cuts:
        return regions
    out = []
    for region in regions:
        if len(region.lines) < 6:
            out.append(region)
            continue
        widths = [max(p[0] for p in line.baseline) - min(p[0] for p in line.baseline)
                  for line in region.lines if line.baseline]
        if len(widths) < 6:
            out.append(region)
            continue
        typical_width = max(1.0, float(np.median(widths)))
        columns: dict[int, list[TextLine]] = {}
        spanning = []
        for line in region.lines:
            if not line.baseline:
                continue
            x0 = min(point[0] for point in line.baseline)
            x1 = max(point[0] for point in line.baseline)
            width = x1 - x0
            line_height = max(1.0, sum(line.heights))
            crossing = [cut for cut in cuts if x0 < cut < x1]
            if crossing and (width >= max(0.68 * page_width, 1.55 * typical_width) or
                             line_height >= 2.5 * float(np.median(
                                 [sum(item.heights) for item in region.lines]))):
                spanning.append(line)
                continue
            center = 0.5 * (x0 + x1)
            column = int(np.searchsorted(cuts, center, side="right"))
            columns.setdefault(column, []).append(line)
        active = [column for column, lines in columns.items() if len(lines) >= 3]
        if len(active) < 2:
            out.append(region)
            continue
        for column, lines in columns.items():
            if column not in active:
                center = float(np.median([
                    0.5 * (min(p[0] for p in line.baseline) +
                           max(p[0] for p in line.baseline)) for line in lines]))
                target = min(active, key=lambda item: abs(item - column))
                columns[target].extend(lines)
        for column in active:
            lines = sorted(columns[column], key=lambda line: float(np.mean(
                [point[1] for point in line.baseline])))
            out.append(Region(lines=lines, polygon=_region_hull(lines)))
        if spanning:
            spanning.sort(key=lambda line: float(np.mean([p[1] for p in line.baseline])))
            out.append(Region(lines=spanning, polygon=_region_hull(spanning)))
    return out


def _resample_predicted_baseline(xs: np.ndarray, ys: np.ndarray,
                                 max_points: int = 10):



    if np.all(xs[1:] >= xs[:-1]):
        sorted_x = xs
        sorted_y = ys.astype(np.float64, copy=False)
    else:
        order = np.argsort(xs, kind="stable")
        sorted_x = xs[order]
        sorted_y = ys[order].astype(np.float64, copy=False)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_x)) + 1))
    unique_x = sorted_x[starts]
    if unique_x.size < 2:
        return None
    counts = np.diff(np.append(starts, sorted_x.size))
    count = max(2, min(max_points, unique_x.size // 10))
    selected = np.linspace(0, unique_x.size - 1, count).astype(np.int64)
    sizes = counts[selected]
    low = (sizes - 1) // 2
    high = sizes // 2
    low_indices = starts[selected] + low
    high_indices = starts[selected] + high
    ordered_within_x = np.all((sorted_x[1:] != sorted_x[:-1]) |
                              (sorted_y[1:] >= sorted_y[:-1]))
    if ordered_within_x:
        medians = 0.5 * (sorted_y[low_indices] + sorted_y[high_indices])
        return [(int(x), int(y)) for x, y in
                zip(unique_x[selected], np.rint(medians))]
    baseline = []
    for index, size, low_index, high_index in zip(selected, sizes, low, high):
        values = np.partition(sorted_y[starts[index]:starts[index] + size],
                              (low_index, high_index))
        median_y = 0.5 * (values[low_index] + values[high_index])
        baseline.append((int(unique_x[index]), int(np.rint(median_y))))
    return baseline


def extract_core_lines(maps: np.ndarray, page_gray: np.ndarray = None,
                       gutter_cuts: list[float] | None = None,
                       page_ink: np.ndarray | None = None) -> list[TextLine]:
    values = np.asarray(maps, dtype=np.float32)
    if values.ndim != 3 or values.shape[2] != 5:
        raise ValueError(f"core maps must have shape [H,W,5], got {values.shape}")
    height, width = values.shape[:2]
    binary = (values[:, :, 0] > CORE_THRESHOLD).astype(np.uint8)
    if int(binary.sum()) == 0:
        return []
    core_heights = values[:, :, 2] + values[:, :, 3]
    observed_heights = core_heights[binary > 0]
    observed_heights = observed_heights[observed_heights > 0]
    median_height = float(np.median(observed_heights)) if observed_heights.size else 12.0
    if gutter_cuts is None:
        gutter_cuts, page_ink = _page_gutters(values, page_gray, median_height)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    valid_components = ((stats[:, cv2.CC_STAT_AREA] >= 6) &
                        (stats[:, cv2.CC_STAT_WIDTH] >= 6))
    valid_components[0] = False
    all_ys, all_xs = np.nonzero(labels)
    component_ids = labels[all_ys, all_xs]
    selected = valid_components[component_ids]
    all_ys = all_ys[selected]
    all_xs = all_xs[selected]
    component_ids = component_ids[selected]
    order = np.argsort(component_ids, kind="stable")
    all_ys = all_ys[order]
    all_xs = all_xs[order]
    component_ids = component_ids[order]
    component_offsets = np.empty(count + 1, dtype=np.int64)
    component_offsets[0] = 0
    np.cumsum(np.bincount(component_ids, minlength=count), out=component_offsets[1:])
    lines = []
    for label in np.flatnonzero(valid_components):
        x, y, component_width, component_height, area = stats[label]
        start, end = component_offsets[label:label + 2]
        ys, xs = all_ys[start:end], all_xs[start:end]
        expected_height = float(np.median(core_heights[ys, xs])) if xs.size else median_height
        expected_height = max(2.0, expected_height)
        predicted_y, tracks = _component_tracks((component_height, component_width),
                                                ys, xs, values[:, :, 1], x, y,
                                                expected_height)
        if not tracks:
            tracks = [None]
        for track in tracks:
            track_x = xs if track is None else xs[track]
            track_y = predicted_y if track is None else predicted_y[track]
            track_width = float(track_x.max() - track_x.min()) if track_x.size else 0.0
            if track_x.size < 6 or track_width < 5:
                continue
            asc = float(np.median(values[ys[track], xs[track], 2]))
            desc = float(np.median(values[ys[track], xs[track], 3]))
            asc = max(1.0, asc)
            desc = max(1.0, desc)
            line_height = max(2.0, asc + desc)
            for selection, low_limit, high_limit in _split_track(
                    track_x, track_y, asc, desc, gutter_cuts, page_ink):
                part_x = track_x[selection]
                part_y = track_y[selection]
                if part_x.size < 6:
                    continue
                part_width = float(part_x.max() - part_x.min())
                if part_width < 5:
                    continue
                baseline = _resample_predicted_baseline(part_x, part_y)
                if baseline is None:
                    continue
                extension = CORE_SHRINK_FRACTION * line_height
                first_x = max(0.0, low_limit, float(part_x.min()) - extension)
                last_x = min(float(width - 1), high_limit, float(part_x.max()) + extension)
                if last_x - first_x < 5:
                    continue
                first_slope = ((baseline[1][1] - baseline[0][1]) /
                               max(1, baseline[1][0] - baseline[0][0]))
                last_slope = ((baseline[-1][1] - baseline[-2][1]) /
                              max(1, baseline[-1][0] - baseline[-2][0]))
                first_y = baseline[0][1] + first_slope * (first_x - baseline[0][0])
                last_y = baseline[-1][1] + last_slope * (last_x - baseline[-1][0])
                baseline[0] = (int(np.rint(first_x)), int(np.rint(first_y)))
                baseline[-1] = (int(np.rint(last_x)), int(np.rint(last_y)))
                polygon = _baseline_to_polygon_normal(baseline, asc, desc,
                                                      min_asc=1.0, min_desc=1.0)
                lines.append(TextLine(baseline=baseline, polygon=polygon,
                                      heights=(asc, desc)))
    return lines


BRIDGE_REACH = 6.0
BRIDGE_ALIGN = 0.5
BRIDGE_GAP = 1.2
BRIDGE_MIN_SUPPORT = 2
BRIDGE_MIN_HEIGHT = 0.6
BRIDGE_ONE_SIDE_SUPPORT = 3


def _cut_line(line: TextLine, cuts: list[float]) -> list[TextLine]:
    xs = np.asarray([point[0] for point in line.baseline], dtype=np.float64)
    ys = np.asarray([point[1] for point in line.baseline], dtype=np.float64)
    asc, desc = line.heights
    line_height = max(2.0, asc + desc)
    edges = [float(xs.min())] + sorted(cuts) + [float(xs.max())]
    parts = []
    for index, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        low = start if index == 0 else start + 0.15 * line_height
        high = end if index == len(edges) - 2 else end - 0.15 * line_height
        if high - low < line_height:
            continue
        count = max(2, min(10, int((high - low) / (2.0 * line_height)) + 2))
        px = np.linspace(low, high, count)
        py = np.interp(px, xs, ys)
        baseline = [(int(np.rint(x)), int(np.rint(y))) for x, y in zip(px, py)]
        polygon = _baseline_to_polygon_normal(baseline, asc, desc, min_asc=1.0, min_desc=1.0)
        parts.append(TextLine(baseline=baseline, polygon=polygon, heights=(asc, desc),
                              large=line.large))
    return parts or [line]


def _band_density(ink: np.ndarray, line: TextLine, x0: int, x1: int) -> np.ndarray:
    xs = np.asarray([point[0] for point in line.baseline], dtype=np.float64)
    ys = np.asarray([point[1] for point in line.baseline], dtype=np.float64)
    asc, desc = line.heights
    columns = np.arange(x0, x1 + 1)
    offsets = np.arange(-int(0.8 * asc), int(0.4 * desc) + 1)
    rows = np.rint(np.interp(columns, xs, ys))[None, :].astype(np.int64) + offsets[:, None]
    rows = np.clip(rows, 0, ink.shape[0] - 1)
    return ink[rows, np.clip(columns, 0, ink.shape[1] - 1)[None, :]].mean(axis=0)


def _gap_cut(ink: np.ndarray | None, line: TextLine, low: float, high: float) -> float | None:
    if ink is None:
        return 0.5 * (low + high)
    x0, x1 = int(np.floor(low)), int(np.ceil(high))
    if x1 <= x0:
        return None
    blank = _band_density(ink, line, x0, x1) <= 0.08
    starts = np.flatnonzero(blank & ~np.r_[False, blank[:-1]])
    ends = np.flatnonzero(blank & ~np.r_[blank[1:], False]) + 1
    if not starts.size:
        return None
    widest = int(np.argmax(ends - starts))
    return float(x0 + 0.5 * (starts[widest] + ends[widest] - 1))


def _split_bridging_lines(lines: list[TextLine], ink: np.ndarray | None,
                          context: list[TextLine] | None = None,
                          min_height: float | None = None) -> list[TextLine]:
    if min_height is None:
        min_height = BRIDGE_MIN_HEIGHT
    targets = len(lines)
    lines = list(lines) + list(context or ())
    if len(lines) < 5:
        return lines[:targets]
    x0 = np.asarray([min(p[0] for p in line.baseline) for line in lines], dtype=np.float64)
    x1 = np.asarray([max(p[0] for p in line.baseline) for line in lines], dtype=np.float64)
    cy = np.asarray([np.mean([p[1] for p in line.baseline]) for line in lines], dtype=np.float64)
    heights = np.asarray([max(2.0, line.heights[0] + line.heights[1]) for line in lines],
                         dtype=np.float64)
    out = []
    for index, line in enumerate(lines[:targets]):
        height = heights[index]
        if x1[index] - x0[index] < 4.0 * height:
            out.append(line)
            continue
        distance = np.abs(cy - cy[index])
        near = np.flatnonzero((distance <= BRIDGE_REACH * height) & (distance > 0.5 * height) &
                              (x1 > x0[index]) & (x0 < x1[index]) &
                              (heights >= min_height * height) & (heights <= 1.6 * height))
        if near.size < 2 * BRIDGE_MIN_SUPPORT:
            out.append(line)
            continue
        above = cy[near] < cy[index]
        left, right = x0[near], x1[near]
        low, high = x0[index] + 1.5 * height, x1[index] - 1.5 * height
        cuts: list[float] = []
        for end in np.unique(right[(right > low) & (right < high)]):
            if cuts and end - cuts[-1] < 1.5 * height:
                continue
            ends = np.abs(right - end) <= BRIDGE_ALIGN * height
            starts = (left >= end - 0.2 * height) & (left <= end + BRIDGE_GAP * height)
            if ends.sum() < BRIDGE_MIN_SUPPORT or starts.sum() < BRIDGE_MIN_SUPPORT:
                continue
            support = ends | starts
            if (support[above].sum() < BRIDGE_MIN_SUPPORT or
                    support[~above].sum() < BRIDGE_MIN_SUPPORT):
                one_sided = any(
                    ends[side].sum() >= BRIDGE_ONE_SIDE_SUPPORT and
                    starts[side].sum() >= BRIDGE_ONE_SIDE_SUPPORT
                    for side in (above, ~above))
                if (ink is None or not one_sided or
                        height > 1.3 * float(np.median(heights[near]))):
                    continue
            crossing = (left < end - height) & (right > end + (BRIDGE_GAP + 1.0) * height)
            if crossing.sum() * 4 > support.sum():
                continue
            cut = _gap_cut(ink, line, float(np.median(right[ends])) - 0.2 * height,
                           float(np.median(left[starts])) + 0.2 * height)
            if cut is not None and low < cut < high:
                cuts.append(cut)
        out.extend(_cut_line(line, cuts) if cuts else [line])
    return out


def core_maps_to_regions(maps: np.ndarray, page_gray: np.ndarray = None) -> list[Region]:
    values = np.asarray(maps, dtype=np.float32)
    core_mask = values[:, :, 0] > CORE_THRESHOLD
    heights = (values[:, :, 2] + values[:, :, 3])[core_mask]
    heights = heights[heights > 0]
    line_height = float(np.median(heights)) if heights.size else 12.0
    map_centers = _map_column_centers(values, line_height)
    gutter_cuts, page_ink = _page_gutters(
        values, page_gray, line_height, allow_weak_seams=len(map_centers) >= 2)
    lines = extract_core_lines(values, page_gray=page_gray,
                               gutter_cuts=gutter_cuts,
                               page_ink=page_ink)
    if not lines:
        return []
    separator = np.maximum(values[:, :, 4], 0)
    lines = _merge_line_fragments(
        lines, separator,
        barriers=[tuple(cut) for cut in gutter_cuts])
    lines = _split_bridging_lines(lines, page_ink)
    groups = _cluster_regions(lines, separator,
                              min_x_overlap_fraction=0.3)
    regions = _assemble_regions(groups)
    block_cuts = [cut[0] for cut in gutter_cuts]
    if len(block_cuts) < 2:
        block_cuts = map_centers
    regions = _split_regions_at_gutters(regions, block_cuts, values.shape[1])
    regions = order_page_regions(regions, separator, page_gray)
    for region in regions:
        if not region.polygon:
            region.polygon = _region_hull(region.lines)
    return regions
