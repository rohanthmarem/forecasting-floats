import numpy as np
from numba import njit

from tracks import KM

REACH = np.array([30.0, 55.0, 75.0, 90.0, 105.0])


@njit
def settle(x, y, reach, cap=3.0, rounds=40):
    mx, my = np.median(x), np.median(y)
    floor = 0.02 * reach
    for _ in range(rounds):
        total = sx = sy = 0.0
        for i in range(len(x)):
            r = np.sqrt((x[i] - mx) ** 2 + (y[i] - my) ** 2)
            w = 1.0 / max(r, floor) / (1.0 + np.exp((r / reach - cap) / 0.15))
            total += w
            sx += w * x[i]
            sy += w * y[i]
        mx, my = sx / (total + 1e-12), sy / (total + 1e-12)
    return mx, my


@njit
def centres(paths, first=1):
    B, M, L, _ = paths.shape
    out = np.empty((B, L, 2))
    for b in range(B):
        for k in range(L):
            lat0, lon0 = paths[b, first:, k, 0].mean(), paths[b, first:, k, 1].mean()
            c = np.cos(np.radians(lat0))
            x, y = (paths[b, first:, k, 1] - lon0) * KM * c, (paths[b, first:, k, 0] - lat0) * KM
            mx, my = settle(x, y, REACH[k])
            out[b, k, 0] = lat0 + my / KM
            out[b, k, 1] = lon0 + mx / KM / c
    return out
