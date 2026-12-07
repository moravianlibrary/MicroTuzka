from __future__ import annotations

import cv2
import numpy as np
import threading

from .backend import is_cupy_array


_CUPY_GRAY_KERNEL = None
_CUPY_GRAY_KERNEL_LOCK = threading.Lock()


def _cupy_gray_kernel(cp):
    global _CUPY_GRAY_KERNEL
    if _CUPY_GRAY_KERNEL is None:
        with _CUPY_GRAY_KERNEL_LOCK:
            if _CUPY_GRAY_KERNEL is None:
                _CUPY_GRAY_KERNEL = cp.ElementwiseKernel(
                    "uint8 b, uint8 g, uint8 r", "uint8 gray",
                    "gray = (unsigned char)(((unsigned int)b * 1868u + "
                    "(unsigned int)g * 9617u + (unsigned int)r * 4899u + "
                    "8192u) >> 14);",
                    "microtuzka_bgr_to_gray")
    return _CUPY_GRAY_KERNEL


_RESIZE_KERNEL = r'''extern "C" __global__
void resize_u8(const unsigned char* src, unsigned char* dst,
               int ih, int iw, int channels, int oh, int ow, int mode) {
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  int total = oh * ow * channels;
  if (p >= total) return;
  int c = p % channels;
  int x = (p / channels) % ow;
  int y = p / (channels * ow);
  double sx = (double)iw / (double)ow;
  double sy = (double)ih / (double)oh;
  double out = 0.0;
  double denom = 0.0;
  if (mode == 0 && (sx >= 1.0 || sy >= 1.0)) {
    double x0 = x * sx, x1 = (x + 1) * sx;
    double y0 = y * sy, y1 = (y + 1) * sy;
    int ix0 = (int)floor(x0), ix1 = (int)ceil(x1);
    int iy0 = (int)floor(y0), iy1 = (int)ceil(y1);
    for (int iy = iy0; iy < iy1; ++iy) {
      double wy = fmax(0.0, fmin(y1, (double)iy + 1.0) - fmax(y0, (double)iy));
      int cy = min(max(iy, 0), ih - 1);
      for (int ix = ix0; ix < ix1; ++ix) {
        double wx = fmax(0.0, fmin(x1, (double)ix + 1.0) - fmax(x0, (double)ix));
        int cx = min(max(ix, 0), iw - 1);
        double w = wx * wy;
        out += (double)src[(cy * iw + cx) * channels + c] * w;
        denom += w;
      }
    }
  } else if (mode == 2) {
    double fx = (x + 0.5) * sx - 0.5;
    double fy = (y + 0.5) * sy - 0.5;
    int bx = (int)floor(fx), by = (int)floor(fy);
    double dx = fx - bx, dy = fy - by;
    int x0 = min(max(bx, 0), iw - 1), x1 = min(max(bx + 1, 0), iw - 1);
    int y0 = min(max(by, 0), ih - 1), y1 = min(max(by + 1, 0), ih - 1);
    double a = src[(y0 * iw + x0) * channels + c];
    double b = src[(y0 * iw + x1) * channels + c];
    double d = src[(y1 * iw + x0) * channels + c];
    double e = src[(y1 * iw + x1) * channels + c];
    out = (1.0-dy) * ((1.0-dx)*a + dx*b) + dy * ((1.0-dx)*d + dx*e);
    denom = 1.0;
  } else {
    double fx = (x + 0.5) * sx - 0.5;
    double fy = (y + 0.5) * sy - 0.5;
    int bx = (int)floor(fx), by = (int)floor(fy);
    double a = -0.75;
    for (int j = -1; j <= 2; ++j) {
      int yy = min(max(by + j, 0), ih - 1);
      double dy = fabs(fy - (by + j));
      double wy = dy <= 1.0 ? ((a + 2.0) * dy - (a + 3.0)) * dy * dy + 1.0 :
                  (dy < 2.0 ? ((a * dy - 5.0 * a) * dy + 8.0 * a) * dy - 4.0 * a : 0.0);
      for (int i = -1; i <= 2; ++i) {
        int xx = min(max(bx + i, 0), iw - 1);
        double dx = fabs(fx - (bx + i));
        double wx = dx <= 1.0 ? ((a + 2.0) * dx - (a + 3.0)) * dx * dx + 1.0 :
                    (dx < 2.0 ? ((a * dx - 5.0 * a) * dx + 8.0 * a) * dx - 4.0 * a : 0.0);
        double w = wx * wy;
        out += (double)src[(yy * iw + xx) * channels + c] * w;
        denom += w;
      }
    }
  }
  out = denom != 0.0 ? out / denom : 0.0;
  int value = (int)nearbyint(out);
  dst[p] = (unsigned char)min(max(value, 0), 255);
}
'''


def _cupy_resize(image, size: tuple[int, int], interpolation: str):
    import cupy as cp

    width, height = map(int, size)
    src = cp.asarray(image)
    if src.ndim == 2:
        channels = 1
        src3 = src[:, :, None]
    elif src.ndim == 3:
        channels = int(src.shape[2])
        src3 = src
    else:
        raise ValueError(f"resize expects [H,W] or [H,W,C], got {src.shape}")
    if (height, width) == src.shape[:2]:
        return src
    if height < 1 or width < 1:
        raise ValueError(f"invalid resize output {(height, width)}")
    src3 = cp.ascontiguousarray(src3, dtype=cp.uint8)
    out = cp.empty((height, width, channels), dtype=cp.uint8)
    kernel = cp.RawKernel(_RESIZE_KERNEL, "resize_u8")
    total = height * width * channels
    kernel(((total + 255) // 256,), (256,),
           (src3, out, np.int32(src3.shape[0]), np.int32(src3.shape[1]),
            np.int32(channels), np.int32(height), np.int32(width),
            np.int32({"area": 0, "cubic": 1, "linear": 2}[interpolation])))
    return out[:, :, 0] if image.ndim == 2 else out


def resize_area(image, size: tuple[int, int]):
    if is_cupy_array(image):
        return _cupy_resize(image, size, "area")
    return cv2.resize(np.asarray(image), tuple(map(int, size)), interpolation=cv2.INTER_AREA)


def resize_page(image, size: tuple[int, int], scale: float):
    if is_cupy_array(image):
        return _cupy_resize(image, size, "area" if scale < 1.0 else "cubic")
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(np.asarray(image), tuple(map(int, size)), interpolation=interpolation)


def resize_linear(image, size: tuple[int, int]):
    if is_cupy_array(image):
        return _cupy_resize(image, size, "linear")
    return cv2.resize(np.asarray(image), tuple(map(int, size)), interpolation=cv2.INTER_LINEAR)


def to_gray(image):
    if not is_cupy_array(image):
        value = np.asarray(image)
        return value if value.ndim == 2 else cv2.cvtColor(value, cv2.COLOR_BGR2GRAY)
    import cupy as cp

    value = cp.asarray(image)
    if value.ndim == 2:
        return value
    if value.ndim != 3 or value.shape[2] not in (3, 4):
        raise ValueError(f"expected gray, BGR, or BGRA image, got {value.shape}")
    
    
    return _cupy_gray_kernel(cp)(value[:, :, 0], value[:, :, 1], value[:, :, 2])


def to_bgr(image):
    if not is_cupy_array(image):
        value = np.asarray(image)
        if value.ndim == 2:
            return cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)
        if value.ndim == 3 and value.shape[2] == 4:
            return cv2.cvtColor(value, cv2.COLOR_BGRA2BGR)
        return value
    import cupy as cp

    value = cp.asarray(image)
    if value.ndim == 2:
        return cp.repeat(value[:, :, None], 3, axis=2)
    if value.ndim == 3 and value.shape[2] == 4:
        return value[:, :, :3]
    if value.ndim == 3 and value.shape[2] == 3:
        return value
    raise ValueError(f"expected gray, BGR, or BGRA image, got {value.shape}")


def page_resize(gray, scale: float):
    height, width = map(int, gray.shape[:2])
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    if size == (width, height):
        return gray
    return resize_page(gray, size, scale)
