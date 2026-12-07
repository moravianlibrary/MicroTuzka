from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np
from .reading_order import order_page


@dataclass
class TextLine:
    baseline: List[Tuple[int, int]]
    polygon: List[Tuple[int, int]]
    heights: Tuple[float, float]
    large: bool = False


@dataclass
class Region:
    lines: List[TextLine] = field(default_factory=list)
    polygon: List[Tuple[int, int]] = field(default_factory=list)


def _resample_baseline(xs: np.ndarray, ys: np.ndarray, max_pts: int = 10):
    if xs.size == 0:
        return None
    order = np.lexsort((ys, xs))
    xs, ys = xs[order], ys[order]
    bounds = np.concatenate(([0], np.flatnonzero(np.diff(xs)) + 1, [xs.size]))
    ux = xs[bounds[:-1]]
    counts = np.diff(bounds)
    lower = bounds[:-1] + (counts - 1) // 2
    upper = bounds[:-1] + counts // 2
    uy = (ys[lower].astype(np.float64) + ys[upper].astype(np.float64)) / 2.0
    n = ux.size
    if n < 2:
        return None
    k = max(2, min(max_pts, n // 10))
    sel = np.linspace(0, n - 1, k).astype(int)
    return [(int(ux[s]), int(np.rint(uy[s]))) for s in sel]


def _baseline_to_polygon_normal(points, asc, desc, min_asc=1.0, min_desc=1.0):
    asc = max(float(asc), min_asc)
    desc = max(float(desc), min_desc)
    if len(points) < 2:
        x, y = points[0]
        return [(x - 2, y - int(asc)), (x + 2, y - int(asc)), (x + 2, y + int(desc)), (x - 2, y + int(desc))]
    pts = np.asarray(points, dtype=np.float32)
    diffs = np.diff(pts, axis=0)
    diffs = np.vstack([diffs, diffs[-1:]])
    angles = np.pi / 2 + np.arctan2(diffs[:, 1], diffs[:, 0])
    up = pts.copy()
    up[:, 0] -= np.cos(angles) * asc
    up[:, 1] -= np.sin(angles) * asc
    down = pts.copy()
    down[:, 0] += np.cos(angles) * desc
    down[:, 1] += np.sin(angles) * desc
    poly = np.vstack([up, down[::-1]])
    return [(int(round(x)), int(round(y))) for x, y in poly]


def _region_hull(lines):
    pts = []
    for ln in lines:
        pts.extend(ln.polygon)
    if len(pts) < 3:
        return pts
    arr = np.array(pts, dtype=np.float32)
    hull = cv2.convexHull(arr)
    return [(int(p[0][0]), int(p[0][1])) for p in hull]


def _line_center_y(ln: TextLine) -> float:
    ys = [p[1] for p in ln.baseline]
    return float(np.mean(ys)) if ys else 0.0


def _line_x_range(ln: TextLine) -> Tuple[int, int]:
    xs = [p[0] for p in ln.baseline]
    return (min(xs), max(xs)) if xs else (0, 0)


def _merge_line_fragments(lines: List[TextLine], sep_map: np.ndarray,
                          gap_factor: float = 1.5, sep_gate: float = 0.2,
                          barriers: Optional[list] = None) -> List[TextLine]:
    n = len(lines)
    if n < 2:
        return lines
    H, W = sep_map.shape
    it = []
    for ln in lines:
        xs = [p[0] for p in ln.baseline]
        ys = [p[1] for p in ln.baseline]
        it.append({"ln": ln, "x0": min(xs), "x1": max(xs), "cy": float(np.mean(ys)),
                   "h": max(1.0, ln.heights[0] + ln.heights[1])})

    spans = [(float(item[1]), float(item[2])) if isinstance(item, (tuple, list))
             else (float(item), float(item)) for item in barriers or ()]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    order = sorted(range(n), key=lambda i: (it[i]["cy"], it[i]["x0"]))
    for ii in range(n):
        i = order[ii]
        for jj in range(ii + 1, n):
            j = order[jj]
            a, b = it[i], it[j]
            if b["cy"] - a["cy"] > max(a["h"], b["h"]):
                break
            h = 0.5 * (a["h"] + b["h"])
            if abs(a["cy"] - b["cy"]) > 0.6 * h:
                continue
            lo, hi = (a, b) if a["x0"] <= b["x0"] else (b, a)
            gap = hi["x0"] - lo["x1"]
            if gap < -0.5 * h or gap > gap_factor * h:
                continue
            if spans:
                seam0, seam1 = min(lo["x1"], hi["x0"]), max(lo["x1"], hi["x0"])
                if any(start <= seam1 and end >= seam0 for start, end in spans):
                    continue
            gx0, gx1 = int(min(lo["x1"], hi["x0"])), int(max(lo["x1"], hi["x0"]) + 1)
            cy = int(0.5 * (a["cy"] + b["cy"]))
            ry0, ry1 = max(0, cy - int(0.5 * h)), min(H, cy + int(0.5 * h) + 1)
            gx0, gx1 = max(0, gx0), min(W, gx1)
            if gx1 > gx0 and ry1 > ry0 and float(sep_map[ry0:ry1, gx0:gx1].max()) > sep_gate:
                continue
            parent[find(i)] = find(j)

    groups: dict = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(it[i])

    out: List[TextLine] = []
    for grp in groups.values():
        if len(grp) == 1:
            out.append(grp[0]["ln"])
            continue
        pts = [p for g in grp for p in g["ln"].baseline]
        xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
        bl = _resample_baseline(xs, ys)
        if bl is None:
            out.append(max(grp, key=lambda g: g["x1"] - g["x0"])["ln"])
            continue
        asc = float(np.mean([g["ln"].heights[0] for g in grp]))
        desc = float(np.mean([g["ln"].heights[1] for g in grp]))
        poly = _baseline_to_polygon_normal(bl, asc, desc, min_asc=1.0, min_desc=1.0)
        out.append(TextLine(baseline=[(int(x), int(y)) for x, y in bl],
                            polygon=[(int(x), int(y)) for x, y in poly],
                            heights=(asc, desc)))
    return out


def _separator_prefix(baseline: List[Tuple[int, int]], shift: float,
                      sep_map: np.ndarray) -> tuple[int, np.ndarray]:
    height, width = sep_map.shape
    points = np.asarray(baseline, dtype=np.int32).copy()
    points[:, 1] = np.clip(points[:, 1] + int(round(shift)), 0, height - 1)
    x0 = max(0, int(points[:, 0].min()) - 2)
    x1 = min(width, int(points[:, 0].max()) + 2)
    y0 = max(0, int(points[:, 1].min()) - 1)
    y1 = min(height, int(points[:, 1].max()) + 2)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return x0, np.zeros(max(0, x1 - x0) + 1, dtype=np.float64)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    local = points.copy()
    local[:, 0] -= x0
    local[:, 1] -= y0
    if len(local) > 1:
        cv2.polylines(mask, [local.reshape(-1, 1, 2)], False, 1, thickness=3)
    score_by_x = (mask * sep_map[y0:y1, x0:x1]).sum(axis=0, dtype=np.float64)
    return x0, np.concatenate(([0.0], np.cumsum(score_by_x, dtype=np.float64)))


def _cached_separator_penalty(profile: tuple[int, np.ndarray],
                              x1: float, x2: float) -> float:
    x0, prefix = profile
    left = max(0, int(x1) - x0)
    right = min(prefix.size - 1, int(x2) - x0)
    if right <= left:
        return 0.0
    return float(prefix[right] - prefix[left]) / max(1.0, float(x2 - x1))


def _cluster_regions(lines: List[TextLine], sep_map: np.ndarray,
                     paragraph_threshold: float = 0.25,
                     min_x_overlap_fraction: float | None = None) -> List[List[TextLine]]:
    n = len(lines)
    if n == 0:
        return []
    if n == 1:
        return [list(lines)]
    sorted_lines = sorted(lines, key=_line_center_y)
    cys = [_line_center_y(ln) for ln in sorted_lines]
    xr = [_line_x_range(ln) for ln in sorted_lines]
    tot_h = [max(1.0, ln.heights[0] + ln.heights[1]) for ln in sorted_lines]
    median_h = float(np.median(tot_h))
    max_vgap = 3.0 * median_h
    min_x_overlap = (5.0 if min_x_overlap_fraction is None else
                     max(5.0, float(min_x_overlap_fraction) * median_h))
    separator_profiles = [(
        _separator_prefix(line.baseline, -line.heights[0], sep_map),
        _separator_prefix(line.baseline, +line.heights[1], sep_map),
    ) for line in sorted_lines]

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        xi0, xi1 = xr[i]
        cyi = cys[i]
        for j in range(i + 1, n):
            if cys[j] - cyi > max_vgap:
                break
            xj0, xj1 = xr[j]
            overlap_x0 = max(xi0, xj0)
            overlap_x1 = min(xi1, xj1)
            if overlap_x1 - overlap_x0 <= min_x_overlap:
                continue
            if cys[i] < cys[j]:
                penalty = max(
                    _cached_separator_penalty(separator_profiles[i][1], overlap_x0, overlap_x1),
                    _cached_separator_penalty(separator_profiles[j][0], overlap_x0, overlap_x1),
                )
            else:
                penalty = max(
                    _cached_separator_penalty(separator_profiles[i][0], overlap_x0, overlap_x1),
                    _cached_separator_penalty(separator_profiles[j][1], overlap_x0, overlap_x1),
                )
            if penalty < paragraph_threshold:
                union(i, j)

    groups: dict = defaultdict(list)
    for i, ln in enumerate(sorted_lines):
        groups[find(i)].append(ln)
    return list(groups.values())


def _assemble_regions(line_groups: List[List[TextLine]]) -> List[Region]:
    regions = []
    for group in line_groups:
        if not group:
            continue
        ordered = sorted(group, key=_line_center_y)
        regions.append(Region(lines=ordered, polygon=_region_hull(ordered)))
    return regions


def _region_bbox(r: Region) -> Tuple[int, int, int, int]:
    pts = r.polygon if r.polygon else [p for ln in r.lines for p in ln.polygon]
    if not pts:
        return (0, 0, 0, 0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _order_regions(regions: List[Region]) -> List[Region]:
    if not regions:
        return []
    bboxes = [_region_bbox(r) for r in regions]
    order = sorted(range(len(regions)), key=lambda i: bboxes[i][1])
    bands: List[List[int]] = []
    for i in order:
        y0, y1 = bboxes[i][1], bboxes[i][3]
        placed = False
        for band in bands:
            by0 = min(bboxes[k][1] for k in band)
            by1 = max(bboxes[k][3] for k in band)
            ov = min(y1, by1) - max(y0, by0)
            if ov > 0.5 * max(1, min(y1 - y0, by1 - by0)):
                band.append(i)
                placed = True
                break
        if not placed:
            bands.append([i])
    out = []
    for band in bands:
        widths = sorted(bboxes[i][2] - bboxes[i][0] for i in band)
        med_w = max(1.0, widths[len(widths) // 2])
        col_of = {}
        col = 0
        prev = None
        for i in sorted(band, key=lambda i: (bboxes[i][0] + bboxes[i][2]) / 2.0):
            c = (bboxes[i][0] + bboxes[i][2]) / 2.0
            if prev is not None and c - prev > 0.5 * med_w:
                col += 1
            col_of[i] = col
            prev = c
        band.sort(key=lambda i: (col_of[i], bboxes[i][1]))
        for i in band:
            out.append(regions[i])
    return out


def order_page_regions(regions: List[Region], sep_map: np.ndarray,
                       page_gray: np.ndarray = None) -> List[Region]:
    return order_page(regions, sep_map, page_gray)


