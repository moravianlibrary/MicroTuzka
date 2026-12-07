from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path


_CM_PER_INCH = 2.54
_MM_PER_INCH = 25.4
_MIN_DECLARED_DPI = 100
_MAX_DPI = 20000

_TAG_X_RESOLUTION = 0x011A
_TAG_Y_RESOLUTION = 0x011B
_TAG_RESOLUTION_UNIT = 0x0128
_TYPE_SHORT = 3
_TYPE_RATIONAL = 5


def _plausible(value: float | None, minimum: int = 1) -> int | None:
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    dpi = int(round(value))
    return dpi if minimum <= dpi <= _MAX_DPI else None


def _tiff_dpi(handle, base: int = 0) -> int | None:
    handle.seek(base)
    header = handle.read(8)
    if len(header) < 8:
        return None
    if header[:2] == b"II":
        order = "little"
    elif header[:2] == b"MM":
        order = "big"
    else:
        return None

    def number(raw: bytes) -> int:
        return int.from_bytes(raw, order)

    handle.seek(base + number(header[4:8]))
    count_raw = handle.read(2)
    if len(count_raw) < 2:
        return None
    entries = handle.read(number(count_raw) * 12)
    unit = 2
    pointers: dict[int, int] = {}
    for offset in range(0, len(entries) - 11, 12):
        entry = entries[offset:offset + 12]
        tag = number(entry[0:2])
        kind = number(entry[2:4])
        if tag == _TAG_RESOLUTION_UNIT and kind == _TYPE_SHORT:
            unit = number(entry[8:10])
        elif tag in (_TAG_X_RESOLUTION, _TAG_Y_RESOLUTION) and kind == _TYPE_RATIONAL:
            pointers[tag] = number(entry[8:12])

    if unit == 1:
        return None
    resolutions = {}
    for tag, pointer in pointers.items():
        handle.seek(base + pointer)
        rational = handle.read(8)
        if len(rational) < 8:
            continue
        denominator = number(rational[4:8])
        if denominator:
            resolutions[tag] = number(rational[0:4]) / denominator

    value = resolutions.get(_TAG_X_RESOLUTION) or resolutions.get(_TAG_Y_RESOLUTION)
    if value is None:
        return None
    return _plausible(value if unit == 2 else value * _CM_PER_INCH)


def _jpeg_dpi(handle) -> int | None:
    handle.seek(2)
    jfif = None
    while True:
        marker = handle.read(2)
        if len(marker) < 2 or marker[0] != 0xFF:
            return jfif
        code = marker[1]
        if code in (0xDA, 0xD9):
            return jfif
        if code == 0x01 or 0xD0 <= code <= 0xD8:
            continue
        length_raw = handle.read(2)
        if len(length_raw) < 2:
            return jfif
        length = int.from_bytes(length_raw, "big") - 2
        if length < 0:
            return jfif
        payload_start = handle.tell()
        header = handle.read(min(length, 16))
        if code == 0xE0 and header[:5] == b"JFIF\x00" and len(header) >= 12:
            unit = header[7]
            density = int.from_bytes(header[8:10], "big")
            if unit == 1:
                jfif = _plausible(density)
            elif unit == 2:
                jfif = _plausible(density * _CM_PER_INCH)
        elif code == 0xE1 and header[:6] == b"Exif\x00\x00":
            exif = _tiff_dpi(handle, payload_start + 6)
            exif = _plausible(exif, _MIN_DECLARED_DPI)
            if exif is not None:
                return exif
        handle.seek(payload_start + length)


def _png_dpi(handle) -> int | None:
    handle.seek(8)
    while True:
        header = handle.read(8)
        if len(header) < 8:
            return None
        length = int.from_bytes(header[:4], "big")
        kind = header[4:8]
        if kind == b"pHYs":
            chunk = handle.read(min(length, 9))
            if len(chunk) < 9 or chunk[8] != 1:
                return None
            return _plausible(int.from_bytes(chunk[:4], "big") * 0.0254)
        if kind in (b"IDAT", b"IEND"):
            return None
        handle.seek(length + 4, 1)


def _read_box(handle, limit: int | None = None):
    start = handle.tell()
    if limit is not None and start + 8 > limit:
        return None
    header = handle.read(8)
    if len(header) < 8:
        return None
    length = int.from_bytes(header[:4], "big")
    kind = header[4:8]
    payload_start = handle.tell()
    if length == 1:
        extended = handle.read(8)
        if len(extended) < 8:
            return None
        length = int.from_bytes(extended, "big")
        payload_start = handle.tell()
    elif length == 0:
        current = handle.tell()
        handle.seek(0, 2)
        length = handle.tell() - start
        handle.seek(current)
    if length < payload_start - start:
        return None
    end = start + length
    if limit is not None and end > limit:
        return None
    return kind, payload_start, end


def _resolution_box_dpi(handle, start: int, end: int) -> int | None:
    handle.seek(start)
    while handle.tell() < end:
        box = _read_box(handle, end)
        if box is None:
            return None
        kind, payload_start, box_end = box
        if kind in (b"resc", b"resd"):
            handle.seek(payload_start)
            data = handle.read(min(10, box_end - payload_start))
            if len(data) < 10:
                handle.seek(box_end)
                continue
            v_num = int.from_bytes(data[0:2], "big")
            v_den = int.from_bytes(data[2:4], "big")
            h_num = int.from_bytes(data[4:6], "big")
            h_den = int.from_bytes(data[6:8], "big")
            v_exp = int.from_bytes(data[8:9], "big", signed=True)
            h_exp = int.from_bytes(data[9:10], "big", signed=True)
            values = []
            if h_den:
                values.append(h_num / h_den * (10 ** h_exp))
            if v_den:
                values.append(v_num / v_den * (10 ** v_exp))
            for value in values:
                dpi = _plausible(value * 0.0254, _MIN_DECLARED_DPI)
                if dpi is not None:
                    return dpi
        handle.seek(box_end)
    return None


def _jp2_dpi(handle) -> int | None:
    handle.seek(0)
    while True:
        box = _read_box(handle)
        if box is None:
            return None
        kind, payload_start, box_end = box
        if kind == b"jp2h":
            handle.seek(payload_start)
            while handle.tell() < box_end:
                child = _read_box(handle, box_end)
                if child is None:
                    break
                child_kind, child_start, child_end = child
                if child_kind == b"res ":
                    dpi = _resolution_box_dpi(handle, child_start, child_end)
                    if dpi is not None:
                        return dpi
                handle.seek(child_end)
            return None
        handle.seek(box_end)


def _declared_dpi(handle) -> int | None:
    handle.seek(0)
    signature = handle.read(8)
    handle.seek(0)
    if signature[:2] == b"\xff\xd8":
        return _jpeg_dpi(handle)
    if signature == b"\x89PNG\r\n\x1a\n":
        return _png_dpi(handle)
    if signature[:4] in (b"II*\x00", b"MM\x00*"):
        return _tiff_dpi(handle)
    if signature[4:8] == b"jP  " or signature[4:8] == b"ftyp":
        return _jp2_dpi(handle)
    return None


def read_image_dpi(source: str | Path | bytes | bytearray | memoryview) -> int | None:
    try:
        if isinstance(source, (str, Path)):
            with open(source, "rb") as handle:
                return _plausible(_declared_dpi(handle), _MIN_DECLARED_DPI)
        with BytesIO(bytes(source)) as handle:
            return _plausible(_declared_dpi(handle), _MIN_DECLARED_DPI)
    except (OSError, ValueError):
        return None


def dpi_from_page_width(pixel_width: int, page_width_mm: float) -> int | None:
    if pixel_width < 1 or not math.isfinite(page_width_mm) or page_width_mm <= 0:
        return None
    return _plausible(pixel_width / (page_width_mm / _MM_PER_INCH))


def resolve_alto_dpi(configured_dpi: int | None, image_dpi: int | None,
                     pixel_width: int, page_width_mm: float) -> int | None:
    return (configured_dpi if configured_dpi and configured_dpi > 0 else
            image_dpi if image_dpi and image_dpi > 0 else
            dpi_from_page_width(pixel_width, page_width_mm))
