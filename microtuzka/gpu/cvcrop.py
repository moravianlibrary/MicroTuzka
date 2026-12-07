from __future__ import annotations

from functools import lru_cache
import numpy as np

INTER_BITS = 5
INTER_TAB = 1 << INTER_BITS
COEF_BITS = 15
COEF_SCALE = 1 << COEF_BITS
RESIZE_COEF_SCALE = 1 << 11
TARGET_HEIGHT = 40

MODE_AREA, MODE_AREA_FAST, MODE_LINEAR = 0, 1, 2


def bilinear_table() -> np.ndarray:
    table = np.zeros((INTER_TAB * INTER_TAB, 4), np.int32)
    for ay in range(INTER_TAB):
        for ax in range(INTER_TAB):
            fx, fy = ax / INTER_TAB, ay / INTER_TAB
            weights = np.array([(1 - fy) * (1 - fx), (1 - fy) * fx,
                                fy * (1 - fx), fy * fx], np.float32)
            fixed = np.array([int(round(float(v) * COEF_SCALE)) for v in weights], np.int64)
            diff = int(fixed.sum()) - COEF_SCALE
            if diff < 0:
                fixed[int(np.argmax(fixed))] -= diff
            elif diff > 0:
                fixed[int(np.argmin(fixed))] -= diff
            table[ay * INTER_TAB + ax] = fixed
    return table


@lru_cache(maxsize=1024)
def _area_entries(ssize: int, dsize: int, scale: float):
    fs1 = np.arange(dsize, dtype=np.float64) * scale
    fs2 = fs1 + scale
    cell = np.minimum(scale, ssize - fs1)
    s2 = np.minimum(np.floor(fs2).astype(np.int64), ssize - 1)
    s1 = np.minimum(np.ceil(fs1).astype(np.int64), s2)
    left = (s1 - fs1) > 1e-3
    right = (fs2 - s2) > 1e-3
    middle = s2 - s1
    counts = left.astype(np.int64) + middle + right.astype(np.int64)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    owner = np.repeat(np.arange(dsize), counts)
    k = np.arange(int(counts.sum())) - starts - left[owner]
    is_left = k < 0
    is_right = k >= middle[owner]
    src = np.where(is_left, s1[owner] - 1, np.where(is_right, s2[owner], s1[owner] + k))
    c = cell[owner]
    weight = np.where(is_left, (s1[owner] - fs1[owner]) / c,
                      np.where(is_right,
                               np.minimum(np.minimum(fs2[owner] - s2[owner], 1.0), c) / c,
                               1.0 / c))
    return counts.astype(np.int32), src.astype(np.int32), weight.astype(np.float32)


@lru_cache(maxsize=1024)
def _linear_coefs(ssize: int, dsize: int):
    inv = dsize / ssize
    scale = 1.0 / inv
    offsets = np.zeros(dsize, np.int32)
    weights = np.zeros((dsize, 2), np.int32)
    for d in range(dsize):
        s = int(np.floor(d * scale))
        f = np.float32((d + 1) - (s + 1) * inv)
        f = np.float32(0) if f <= 0 else np.float32(f - np.floor(f))
        if s < 0:
            f, s = np.float32(0), 0
        if s >= ssize - 1:
            f, s = np.float32(0), ssize - 1
        offsets[d] = s
        weights[d] = (int(round(float(np.float32(1) - f) * RESIZE_COEF_SCALE)),
                      int(round(float(f) * RESIZE_COEF_SCALE)))
    return offsets, weights


class CropPlan:

    def __init__(self, items: list[dict], out_widths: np.ndarray):
        n = len(items)
        self.count = n
        self.raw_h = np.asarray([item["raw_h"] for item in items], np.int32)
        self.raw_w = np.asarray([item["raw_w"] for item in items], np.int32)
        self.out_w = np.asarray(out_widths, np.int32)
        self.max_w = int(self.out_w.max()) if n else 0
        self.inverse = np.stack([np.asarray(item["warp_matrix"], np.float64).reshape(9)
                                 for item in items]) if n else np.zeros((0, 9))
        raw_sizes = self.raw_h.astype(np.int64) * self.raw_w.astype(np.int64)
        self.raw_offsets = np.concatenate([[0], np.cumsum(raw_sizes)]).astype(np.int64)
        self.mode = np.zeros(n, np.int32)
        self.fast_k = np.zeros((n, 2), np.int32)
        x_start = np.concatenate([[0], np.cumsum(self.out_w)]).astype(np.int32)
        self.x_base = x_start[:-1]
        x_total = int(x_start[-1])
        self.x_ptr = np.zeros(x_total + 1, np.int32)
        self.y_ptr = np.zeros(n * TARGET_HEIGHT + 1, np.int32)
        x_src, x_w, y_src, y_w = [], [], [], []
        x_counts = np.zeros(x_total, np.int32)
        y_counts = np.zeros(n * TARGET_HEIGHT, np.int32)
        self.x_lin = np.zeros((x_total, 3), np.int32)
        self.y_lin = np.zeros((n * TARGET_HEIGHT, 3), np.int32)
        for i in range(n):
            sh, sw = int(self.raw_h[i]), int(self.raw_w[i])
            dw, dh = int(self.out_w[i]), TARGET_HEIGHT
            scale_x, scale_y = 1.0 / (dw / sw), 1.0 / (dh / sh)
            xb, yb = int(self.x_base[i]), i * TARGET_HEIGHT
            if scale_x >= 1 and scale_y >= 1:
                if float(int(scale_x)) == scale_x and float(int(scale_y)) == scale_y:
                    self.mode[i] = MODE_AREA_FAST
                    self.fast_k[i] = (int(scale_x), int(scale_y))
                    continue
                self.mode[i] = MODE_AREA
                counts, src, weight = _area_entries(sw, dw, scale_x)
                x_counts[xb:xb + dw] = counts
                x_src.append(src)
                x_w.append(weight)
                counts, src, weight = _area_entries(sh, dh, scale_y)
                y_counts[yb:yb + dh] = counts
                y_src.append(src)
                y_w.append(weight)
            else:
                self.mode[i] = MODE_LINEAR
                xo, xa = _linear_coefs(sw, dw)
                yo, ya = _linear_coefs(sh, dh)
                self.x_lin[xb:xb + dw, 0] = xo
                self.x_lin[xb:xb + dw, 1:] = xa
                self.y_lin[yb:yb + dh, 0] = yo
                self.y_lin[yb:yb + dh, 1:] = ya
        self.x_ptr[1:] = np.cumsum(x_counts)
        self.y_ptr[1:] = np.cumsum(y_counts)
        self.x_src = np.concatenate(x_src) if x_src else np.zeros(1, np.int32)
        self.x_w = np.concatenate(x_w) if x_w else np.zeros(1, np.float32)
        self.y_src = np.concatenate(y_src) if y_src else np.zeros(1, np.int32)
        self.y_w = np.concatenate(y_w) if y_w else np.zeros(1, np.float32)

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], count: int,
                    max_w: int) -> "CropPlan":
        plan = cls.__new__(cls)
        plan.count = int(count)
        plan.max_w = int(max_w)
        for name, value in arrays.items():
            setattr(plan, name, value)
        return plan


_KERNELS = r'''
extern "C" __global__
void warp_lines(const unsigned char* src, int src_h, int src_w,
                const double* inv, const int* raw_w, const long long* offsets,
                int count, const int* table, unsigned char* raw) {
  long long p = (long long)blockDim.x * blockIdx.x + threadIdx.x;
  long long total = offsets[count];
  if (p >= total) return;
  int lo = 0, hi = count - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (offsets[mid] <= p) lo = mid; else hi = mid - 1;
  }
  int n = lo;
  long long local = p - offsets[n];
  int w = raw_w[n];
  int x = (int)(local % w);
  int y = (int)(local / w);
  const double* M = inv + 9 * n;
  double X0 = M[1] * y + M[2];
  double Y0 = M[4] * y + M[5];
  double W0 = M[7] * y + M[8];
  double W = W0 + M[6] * x;
  W = W != 0.0 ? 32.0 / W : 0.0;
  double fX = fmax(-2147483648.0, fmin(2147483647.0, (X0 + M[0] * x) * W));
  double fY = fmax(-2147483648.0, fmin(2147483647.0, (Y0 + M[3] * x) * W));
  int X = __double2int_rn(fX);
  int Y = __double2int_rn(fY);
  int x0 = X >> 5, y0 = Y >> 5;
  const int* t = table + 4 * ((Y & 31) * 32 + (X & 31));
  int xa = min(max(x0, 0), src_w - 1), xb = min(max(x0 + 1, 0), src_w - 1);
  int ya = min(max(y0, 0), src_h - 1), yb = min(max(y0 + 1, 0), src_h - 1);
  for (int c = 0; c < 3; ++c) {
    int v = src[(ya * src_w + xa) * 3 + c] * t[0] + src[(ya * src_w + xb) * 3 + c] * t[1] +
            src[(yb * src_w + xa) * 3 + c] * t[2] + src[(yb * src_w + xb) * 3 + c] * t[3];
    v = (v + (1 << 14)) >> 15;
    raw[(offsets[n] + local) * 3 + c] = (unsigned char)min(max(v, 0), 255);
  }
}

__device__ int resize_channel(const unsigned char* raw, int w, int mode,
                              int dx, int dy, int c, int kx, int ky,
                              int xi, int yi,
                              const int* x_ptr, const int* x_src, const float* x_w,
                              const int* y_ptr, const int* y_src, const float* y_w) {
  if (mode == 1) {
    int s = 0;
    for (int j = 0; j < ky; ++j)
      for (int k = 0; k < kx; ++k)
        s += raw[((dy * ky + j) * w + dx * kx + k) * 3 + c];
    if (kx == 2 && ky == 2) return (s + 2) >> 2;
    float v = __fmul_rn((float)s, 1.0f / (float)(kx * ky));
    return __float2int_rn(v);
  }
  if (mode == 0) {
    float acc = 0.0f;
    for (int j = y_ptr[yi]; j < y_ptr[yi + 1]; ++j) {
      const unsigned char* row = raw + (long long)y_src[j] * w * 3;
      float h = 0.0f;
      for (int k = x_ptr[xi]; k < x_ptr[xi + 1]; ++k)
        h = __fadd_rn(h, __fmul_rn((float)row[x_src[k] * 3 + c], x_w[k]));
      acc = __fadd_rn(acc, __fmul_rn(y_w[j], h));
    }
    return __float2int_rn(acc);
  }
  return 0;
}

extern "C" __global__
void resize_gray(const unsigned char* raw, const long long* offsets,
                 const int* raw_h, const int* raw_w, const int* out_w, const int* mode,
                 const int* fast_k, const int* x_base,
                 const int* x_ptr, const int* x_src, const float* x_w,
                 const int* y_ptr, const int* y_src, const float* y_w,
                 const int* x_lin, const int* y_lin,
                 int count, int max_w, unsigned char* out) {
  long long p = (long long)blockDim.x * blockIdx.x + threadIdx.x;
  long long total = (long long)count * 40 * max_w;
  if (p >= total) return;
  int dx = (int)(p % max_w);
  int dy = (int)((p / max_w) % 40);
  int n = (int)(p / ((long long)40 * max_w));
  if (dx >= out_w[n]) { out[p] = 255; return; }
  const unsigned char* img = raw + offsets[n] * 3;
  int w = raw_w[n], h = raw_h[n], m = mode[n];
  int xi = x_base[n] + dx, yi = n * 40 + dy;
  int bgr[3];
  for (int c = 0; c < 3; ++c) {
    int v;
    if (m == 2) {
      int xo = x_lin[3 * xi], a0 = x_lin[3 * xi + 1], a1 = x_lin[3 * xi + 2];
      int x1 = min(xo + 1, w - 1);
      int yo = y_lin[3 * yi], b0 = y_lin[3 * yi + 1], b1 = y_lin[3 * yi + 2];
      int y1 = min(yo + 1, h - 1);
      const unsigned char* r0 = img + (long long)yo * w * 3;
      const unsigned char* r1 = img + (long long)y1 * w * 3;
      int h0 = r0[xo * 3 + c] * a0 + r0[x1 * 3 + c] * a1;
      int h1 = r1[xo * 3 + c] * a0 + r1[x1 * 3 + c] * a1;
      int t = (((h0 >> 4) * b0) >> 16) + (((h1 >> 4) * b1) >> 16);
      v = (t + 2) >> 2;
    } else {
      v = resize_channel(img, w, m, dx, dy, c, fast_k[2 * n], fast_k[2 * n + 1], xi, yi,
                         x_ptr, x_src, x_w, y_ptr, y_src, y_w);
    }
    bgr[c] = min(max(v, 0), 255);
  }
  int g = (bgr[0] * 3735 + bgr[1] * 19235 + bgr[2] * 9798 + (1 << 14)) >> 15;
  out[p] = (unsigned char)min(max(g, 0), 255);
}
'''

_MODULE = None
_TABLE = None


def _module(cp):
    global _MODULE
    if _MODULE is None:
        _MODULE = cp.RawModule(code=_KERNELS, options=("--fmad=false",))
    return _MODULE


def crop_lines(cp, source_bgr, items: list[dict], out_widths: np.ndarray,
               plan: CropPlan | None = None):
    global _TABLE
    plan = plan or CropPlan(items, out_widths)
    if plan.count == 0:
        return cp.empty((0, TARGET_HEIGHT, 0), dtype=cp.uint8)
    if _TABLE is None:
        _TABLE = cp.asarray(bilinear_table().reshape(-1))
    module = _module(cp)
    source = cp.ascontiguousarray(source_bgr, dtype=cp.uint8)
    offsets = cp.asarray(plan.raw_offsets)
    raw = cp.empty(int(plan.raw_offsets[-1]) * 3, dtype=cp.uint8)
    total = int(plan.raw_offsets[-1])
    module.get_function("warp_lines")(
        ((total + 255) // 256,), (256,),
        (source, np.int32(source.shape[0]), np.int32(source.shape[1]),
         cp.asarray(plan.inverse.reshape(-1)), cp.asarray(plan.raw_w), offsets,
         np.int32(plan.count), _TABLE, raw))
    out = cp.empty((plan.count, TARGET_HEIGHT, plan.max_w), dtype=cp.uint8)
    total = plan.count * TARGET_HEIGHT * plan.max_w
    module.get_function("resize_gray")(
        ((total + 255) // 256,), (256,),
        (raw, offsets, cp.asarray(plan.raw_h), cp.asarray(plan.raw_w),
         cp.asarray(plan.out_w), cp.asarray(plan.mode),
         cp.asarray(plan.fast_k.reshape(-1)), cp.asarray(plan.x_base),
         cp.asarray(plan.x_ptr), cp.asarray(plan.x_src), cp.asarray(plan.x_w),
         cp.asarray(plan.y_ptr), cp.asarray(plan.y_src), cp.asarray(plan.y_w),
         cp.asarray(plan.x_lin.reshape(-1)), cp.asarray(plan.y_lin.reshape(-1)),
         np.int32(plan.count), np.int32(plan.max_w), out))
    return out
