import numpy as np
from scipy.linalg import solveh_banded


def precision_matrix(size):
    band = np.zeros((3, size))
    band[0, :-2] = 1.0
    band[0, 1:-1] += 4.0
    band[0, 2:] += 1.0
    band[1, :-2] = -2.0
    band[1, 1:-1] -= 2.0
    band[2, :-2] = 1.0
    band[0, 1:] += 0.011
    band[0, :-1] += 0.011
    band[1, :-1] -= 0.011
    return band / 0.34**2


def report_error(t, ll, z):
    coarse = abs(ll * 5000 - np.rint(ll * 5000)) < 1e-5
    off_grid = abs(ll * 10000 - np.rint(ll * 10000)) > 1e-5
    repeated = np.r_[False, np.diff(ll) == 0]
    jitter = np.mean(abs(np.diff(z, n=2)) > 1.6)
    if coarse.mean() > 0.05 and off_grid.mean() > 0.005:
        suspect = ~coarse
    elif coarse.mean() > 0.94 and repeated.mean() > 0.01:
        suspect = repeated
    elif repeated.mean() > 0.18 and jitter > 0.3:
        suspect = np.ones(len(t), dtype=bool)
    elif off_grid.mean() > 0.6 and jitter > 0.17:
        suspect = abs(t % 1 - 4 / 60) < 0.001
    else:
        return None
    return np.where(suspect | repeated, 1.9, 0.06)


def reconstruct(t, ll, z, initial):
    fallback = initial, np.zeros(61)
    if len(t) < 15 or t[-1] - t[0] < 6:
        return fallback
    error = report_error(t, ll, z)
    if error is None:
        return fallback
    x = initial.copy()
    grid = np.clip(t + 480, 0.0, 480.0)
    j = np.minimum(grid.astype(int), 479)
    f = grid - j
    try:
        for scale in (4.0, 0.95):
            fitted = x[j] + f * (x[j + 1] - x[j])
            residual = abs(z - fitted) / (scale + 1.5 * error)
            weight = 1 / (error**2 * (1.0 + residual**2))
            band = precision_matrix(481)
            rhs = np.zeros(481, dtype=complex)
            np.add.at(band[0], j, (1 - f) ** 2 * weight)
            np.add.at(band[0], j + 1, f**2 * weight)
            np.add.at(band[1], j, f * (1 - f) * weight)
            np.add.at(rhs, j, z * weight * (1 - f))
            np.add.at(rhs, j + 1, z * weight * f)
            x = solveh_banded(band, rhs, lower=True)
        rows = np.arange(300, 481, 3)
        unit = np.zeros((481, len(rows)))
        unit[rows, np.arange(len(rows))] = 1.0
        variance = solveh_banded(band, unit, lower=True)[rows, np.arange(len(rows))]
    except np.linalg.LinAlgError:
        return fallback
    if not np.isfinite(x).all() or not np.isfinite(variance).all():
        return fallback
    return x, np.clip(1.1 * np.sqrt(np.maximum(variance, 0.0)), 0.0, 9.0)
