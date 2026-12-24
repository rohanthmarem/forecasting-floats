import numpy as np
from scipy.linalg import cho_factor, cho_solve

EARTH_KM = 6371.0088
KM = np.pi / 180 * EARTH_KM
OMEGA = 7.2921e-5
HOUR = 3600.0


def project(lat, lon, lat0, lon0):
    turn = (np.asarray(lon) - lon0 + 180) % 360 - 180
    return turn * KM * np.cos(np.radians(lat0)) + 1j * (np.asarray(lat) - lat0) * KM


def weighted_median(values, weights):
    order = np.argsort(values, axis=1, kind="stable")
    ranked = np.take_along_axis(values, order, 1)
    mass = np.cumsum(np.take_along_axis(weights, order, 1), 1)
    pick = (mass < 0.5 * mass[:, -1:]).sum(1).clip(0, values.shape[1] - 1)
    return ranked[np.arange(len(values)), pick]


def local_deviation(hours, z, width, floor):
    n = len(hours)
    half = min(12, (n - 1) // 2)
    j = np.arange(n)[:, None] + np.arange(-half, half + 1)[None]
    valid = (j >= 0) & (j < n) & (j != np.arange(n)[:, None])
    j = j.clip(0, n - 1)
    s = hours[j] - hours[:, None]
    q = z[j]
    near = np.where(valid & (np.abs(s) <= width), np.exp(-((s / width) ** 2)), 0)
    enough = (near > 0).sum(1) >= 4
    near = np.where(enough[:, None], near, np.where(valid, 1e-3, 0))
    middle = weighted_median(q.real, near) + 1j * weighted_median(q.imag, near)
    away = np.abs(q - middle[:, None])
    trust = 1 / (1 + (away / (floor + 1.5 * weighted_median(away, near))[:, None]) ** 2) ** 2
    for _ in range(4):
        w = near * trust
        s0, s1, s2 = w.sum(1), (w * s).sum(1), (w * s * s).sum(1)
        q0, q1 = (w * q).sum(1), (w * s * q).sum(1)
        det = s0 * s2 - s1**2 + 1e-9 + 1e-6 * s0 * s0
        level = (s2 * q0 - s1 * q1) / det
        slope = (s0 * q1 - s1 * q0) / det
        miss = np.abs(q - level[:, None] - slope[:, None] * s)
        spread = weighted_median(miss, near) + 1e-3
        trust = 1 / (1 + (miss / (3 * spread)[:, None]) ** 2) ** 2
    return np.where(enough, np.abs(z - level), 0)


def plausible(hours, z):
    keep = np.ones(len(hours), bool)
    for width, floor in ((12, 25.0), (8, 6.0), (6, 3.0)):
        for _ in range(2):
            index = np.flatnonzero(keep)
            if len(index) < 8:
                return keep
            away = local_deviation(hours[index], z[index], width, floor)
            bad = away > max(floor, 7.4 * np.median(away))
            keep[index[bad]] = False
            if not bad.any():
                break
    return keep


def smooth_track(epoch, lat, lon, cutoff, slow_speed=0.25, slow_hours=36.0, spin_speed=0.12, spin_hours=72.0, tide=0.03, window=228):
    chosen = epoch >= cutoff - window * HOUR
    if chosen.sum() < 10:
        chosen = np.ones(len(epoch), bool)
    epoch, lat, lon = epoch[chosen], lat[chosen], lon[chosen]
    lat0 = float(np.median(lat))
    lon0 = float(np.median(lon))
    z = project(lat, lon, lat0, lon0)
    keep = plausible(epoch / HOUR, z)
    epoch, z = epoch[keep], z[keep]
    if len(epoch) > 700:
        thin = np.linspace(0, len(epoch) - 1, 700).astype(int)
        epoch, z = epoch[thin], z[thin]
    coriolis = 2 * OMEGA * np.sin(np.radians(lat0)) * HOUR
    grid = np.arange(-window, 1)
    n = len(grid)
    lag = np.arange(n)
    unit = HOUR / 1000
    a = np.sqrt(3) * lag / slow_hours
    k_slow = (slow_speed * unit) ** 2 * (1 + a) * np.exp(-a)
    k_spin = (spin_speed * unit) ** 2 * np.exp(-lag / spin_hours) * np.exp(-1j * coriolis * lag)
    k_tide = (tide * unit) ** 2 * np.cos(2 * np.pi / 12.4206 * lag) * np.exp(-lag / 240)
    gap = grid[:, None] - grid[None, :]
    far = np.abs(gap)
    slow = k_slow[far]
    fast = np.where(gap >= 0, k_spin[far], np.conj(k_spin[far])) + k_tide[far]
    integral = np.tril(np.ones((n, n))) - 0.5 * np.eye(n)
    integral[:, 0] -= 0.5
    integral[0] = 0
    place = np.clip((epoch - cutoff) / HOUR + window, 0, n - 1 - 1e-9)
    j = place.astype(int)
    w = (place - j)[:, None]
    path = integral[j] * (1 - w) + integral[np.minimum(j + 1, n - 1)] * w
    path_slow, path_fast = path @ slow, path @ fast
    diffuse = 1e4
    base = (path_slow + path_fast) @ path.T + diffuse
    noise = 0.15
    trust = np.ones(len(epoch))
    for _ in range(6):
        factor = cho_factor(base + np.diag(noise**2 / trust), lower=True, check_finite=False)
        alpha = cho_solve(factor, z, check_finite=False)
        miss = np.abs(z - base @ alpha)
        noise = float(np.clip(1.2 * np.sqrt(np.median(miss**2) / np.log(2)), 0.02, 8))
        trust = np.clip(1 / (1 + (miss / (3 * noise)) ** 2) ** 2, 1e-6, 1)
    v_slow = path_slow.T @ alpha
    v_fast = path_fast.conj().T @ alpha
    position = diffuse * alpha.sum() + integral @ (v_slow + v_fast)
    out_lat = lat0 + position.imag / KM
    out_lon = lon0 + position.real / KM / np.cos(np.radians(lat0))

    def respond(series):
        return path_slow.T @ cho_solve(factor, path @ (series * unit), check_finite=False) / unit

    return out_lat, out_lon, v_slow / unit, v_fast / unit, noise, respond
