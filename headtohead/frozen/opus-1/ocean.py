import numpy as np
from scipy.ndimage import gaussian_filter

from tracks import KM, OMEGA

GRAVITY = 9.81
CELL = 0.08


def blur(field, sy, sx):
    seen = np.isfinite(field)
    top = gaussian_filter(np.where(seen, field, 0).astype(np.float64), (sy, sx), mode="nearest", truncate=3.5)
    bottom = gaussian_filter(seen.astype(np.float64), (sy, sx), mode="nearest", truncate=3.5)
    return np.where(seen, top / np.maximum(bottom, 1e-6), np.nan)


def blur_km(field, lat, km, blocks=8):
    if km <= 0:
        return field
    step = CELL * KM
    out = np.empty(field.shape)
    edges = np.linspace(0, len(lat), blocks + 1).astype(int)
    pad = int(np.ceil(3.5 * km / step)) + 1
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = max(0, a - pad), min(len(lat), b + pad)
        sx = km / (step * np.cos(np.radians(lat[(a + b) // 2])))
        out[a:b] = blur(field[lo:hi], km / step, sx)[a - lo : b - lo]
    return out


def geostrophic(height, lat):
    dy = CELL * KM * 1000
    f = 2 * OMEGA * np.sin(np.radians(lat))[:, None]
    dx = dy * np.cos(np.radians(lat))[:, None]
    ex, ey = np.full(height.shape, np.nan), np.full(height.shape, np.nan)
    ex[:, 1:-1] = (height[:, 2:] - height[:, :-2]) / 2
    ey[1:-1] = (height[2:] - height[:-2]) / 2
    return np.nan_to_num(np.stack([-GRAVITY / f * ey / dy, GRAVITY / f * ex / dx])).astype(np.float32)

