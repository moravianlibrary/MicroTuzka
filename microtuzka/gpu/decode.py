from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from .backend import ArrayBackend


_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
             0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def jpeg_shape(path: str | Path) -> tuple[int, int] | None:
    path = Path(path)
    try:
        with path.open('rb') as handle:
            if handle.read(2) != b'\xff\xd8':
                return None
            while True:
                byte = handle.read(1)
                if not byte:
                    return None
                if byte != b'\xff':
                    continue
                marker = handle.read(1)
                while marker == b'\xff':
                    marker = handle.read(1)
                if not marker:
                    return None
                code = marker[0]
                if code in {0xD8, 0xD9} or 0xD0 <= code <= 0xD7 or code == 0x01:
                    continue
                size_bytes = handle.read(2)
                if len(size_bytes) != 2:
                    return None
                size = int.from_bytes(size_bytes, 'big')
                if size < 2:
                    return None
                if code in _JPEG_SOF:
                    frame = handle.read(min(size - 2, 7))
                    if len(frame) < 5:
                        return None
                    height = int.from_bytes(frame[1:3], 'big')
                    width = int.from_bytes(frame[3:5], 'big')
                    return (height, width) if height and width else None
                handle.seek(size - 2, os.SEEK_CUR)
    except OSError:
        return None


def estimate_page_memory_bytes(page, unknown_floor: int = 64 * 1024**2) -> int:
    if hasattr(page, 'image'):
        page = page.image
    if not isinstance(page, (str, Path)):
        value = np.asarray(page)
        height, width = map(int, value.shape[:2])
        pixels = height * width
    else:
        shape = jpeg_shape(page)
        if shape is None:
            return max(int(unknown_floor), Path(page).stat().st_size * 64)
        pixels = shape[0] * shape[1]
    return max(int(unknown_floor), int(pixels * 12 + 32 * 1024**2))


def estimate_batch_memory_bytes(pages) -> int:
    return sum(estimate_page_memory_bytes(page) for page in pages)


class PageDecoder:
    def __init__(self, backend: ArrayBackend):
        self.backend = backend

    def decode(self, paths: list[str | Path]) -> list[object]:
        images = []
        for value in paths:
            path = Path(value)
            encoded = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'could not decode page {path}')
            if self.backend.is_cuda:
                image = self.backend.xp.asarray(image)
            images.append(image)
        return images

