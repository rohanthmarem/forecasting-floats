import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from engine import SOFT
from ocean import blur, blur_km
from tracks import KM, OMEGA

GRAVITY = 9.81
BETA = 2 * OMEGA / 6.371e6
TOP_SPEED = 2.2


def calm_water(eta, wet, lat, dlon, limit=2.5):
    f = 2 * OMEGA * np.sin(np.radians(lat))[:, None]
    dy = (lat[1] - lat[0]) * KM * 1000
    dx = dlon * KM * 1000 * np.cos(np.radians(lat))[:, None]
    filled = np.where(wet, eta, np.nan)
    speed = np.hypot(np.gradient(filled, axis=1) / dx, np.gradient(filled, axis=0) / dy) * GRAVITY / f
    return wet & ~(np.nan_to_num(speed) > limit)


def coarsen(height, factor=2):
    ny, nx = (n // factor * factor for n in height.shape)
    blocks = height[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
    seen = np.isfinite(blocks).sum((1, 3))
    total = np.nansum(blocks, (1, 3))
    return np.where(seen >= factor * factor / 2, total / np.maximum(seen, 1), np.nan)


@njit
def tendency(eta, inner, dx, dy, f, beta, visc, out):
    ny, nx = eta.shape
    zeta = np.zeros((ny, nx))
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            if inner[j, i]:
                zeta[j, i] = GRAVITY / f[j] * ((eta[j, i + 1] - 2 * eta[j, i] + eta[j, i - 1]) / dx[j] ** 2 + (eta[j + 1, i] - 2 * eta[j, i] + eta[j - 1, i]) / dy**2)
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            if not inner[j, i]:
                out[j, i] = 0.0
                continue
            u = -GRAVITY / f[j] * (eta[j + 1, i] - eta[j - 1, i]) / (2 * dy)
            v = GRAVITY / f[j] * (eta[j, i + 1] - eta[j, i - 1]) / (2 * dx[j])
            speed = np.sqrt(u * u + v * v)
            if speed > TOP_SPEED:
                u *= TOP_SPEED / speed
                v *= TOP_SPEED / speed
            zx = (zeta[j, i + 1] - zeta[j, i - 1]) / (2 * dx[j])
            zy = (zeta[j + 1, i] - zeta[j - 1, i]) / (2 * dy)
            lap = (zeta[j, i + 1] - 2 * zeta[j, i] + zeta[j, i - 1]) / dx[j] ** 2 + (zeta[j + 1, i] - 2 * zeta[j, i] + zeta[j - 1, i]) / dy**2
            out[j, i] = f[j] / GRAVITY * (-(u * zx + v * zy) - beta[j] * v + visc * lap)
    return out


class Basin:
    def __init__(self, lat, dlon, wet, wave):
        self.lat = lat
        ny, nx = wet.shape
        self.dy = (lat[1] - lat[0]) * KM * 1000
        self.dx = dlon * KM * 1000 * np.cos(np.radians(lat))
        self.f = 2 * OMEGA * np.sin(np.radians(lat))
        self.beta = BETA * np.cos(np.radians(lat))
        speed = wave(lat)
        inner = np.zeros((ny, nx), bool)
        inner[1:-1, 1:-1] = wet[1:-1, 1:-1] & wet[2:, 1:-1] & wet[:-2, 1:-1] & wet[1:-1, 2:] & wet[1:-1, :-2] & wet[2:, 2:] & wet[:-2, :-2] & wet[2:, :-2] & wet[:-2, 2:]
        self.inner = inner
        index = -np.ones((ny, nx), int)
        index[inner] = np.arange(inner.sum())
        j, i = np.nonzero(inner)
        me = index[j, i]
        rows, cols, data = [me], [me], [-2 / self.dx[j] ** 2 - 2 / self.dy**2 - (self.f[j] / speed[j]) ** 2]
        for dj, di, value in ((0, 1, 1 / self.dx[j] ** 2), (0, -1, 1 / self.dx[j] ** 2), (1, 0, np.full(len(j), 1 / self.dy**2)), (-1, 0, np.full(len(j), 1 / self.dy**2))):
            other = index[j + dj, i + di]
            ok = other >= 0
            rows.append(me[ok])
            cols.append(other[ok])
            data.append(value[ok])
        self.solver = splu(coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols)))).tocsc(), permc_spec="COLAMD")

    def rate(self, eta, visc):
        out = np.zeros(eta.shape)
        tendency(eta, self.inner, self.dx, self.dy, self.f, self.beta, visc, out)
        full = np.zeros(eta.shape)
        full[self.inner] = self.solver.solve(out[self.inner])
        return full

    def evolve(self, eta, hours, dt=1.5, visc=50.0, direction=1, save=24):
        eta = eta.copy()
        kept = [eta.copy()]
        past = []
        step = dt * 3600 * direction
        bound = 1.5 * np.abs(eta).max() + 0.5
        for n in range(int(round(hours / dt))):
            now = self.rate(eta, visc * direction)
            if len(past) == 0:
                eta = eta + step * now
            elif len(past) == 1:
                eta = eta + step * (1.5 * now - 0.5 * past[-1])
            else:
                eta = eta + step * (23 * now - 16 * past[-1] + 5 * past[-2]) / 12
            if not np.abs(eta).max() < bound:
                eta = kept[-1].copy()
                kept += [kept[-1]] * (int(round(hours / save)) + 1 - len(kept))
                break
            past = (past + [now])[-2:]
            if abs((n + 1) * dt / save - round((n + 1) * dt / save)) < 1e-9:
                kept.append(eta.copy())
        return kept


def soften(eta, wet, lat, km, blocks=4):
    if km == 0:
        return eta
    field = np.where(wet, eta, np.nan)
    out = np.empty(eta.shape)
    edges = np.linspace(0, len(lat), blocks + 1).astype(int)
    step = (lat[1] - lat[0]) * KM
    pad = int(3.5 * km / step) + 2
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = max(0, a - pad), min(len(lat), b + pad)
        out[a:b] = blur(field[lo:hi], km / step, km / step / np.cos(np.radians(lat[(a + b) // 2])))[a - lo : b - lo]
    return np.where(wet, out, 0)


def surface_flow(eta, wet, lat):
    dy = (lat[1] - lat[0]) * KM * 1000
    f = 2 * OMEGA * np.sin(np.radians(lat))[:, None]
    dx = dy * np.cos(np.radians(lat))[:, None]
    field = np.where(wet, eta, np.nan)
    return np.nan_to_num(np.stack([-GRAVITY / f * np.gradient(field, axis=0) / dy, GRAVITY / f * np.gradient(field, axis=1) / dx])).astype(np.float32)


def layer_speed(lat):
    return np.interp(lat, [16, 30, 40, 50, 56], [2.7, 2.7, 2.2, 1.5, 1.2])


def evolve_sea(height, sea_lat, sea_t, before=168, after=264, start_km=25):
    coarse = coarsen(blur_km(height, sea_lat, start_km))
    lat = sea_lat[0] + 0.04 + 0.16 * np.arange(coarse.shape[0])
    wet = np.isfinite(coarse)
    eta = np.where(wet, coarse, 0)
    basin = Basin(lat, 0.16, calm_water(eta, wet, lat, 0.16), layer_speed)
    ahead = basin.evolve(eta, after, 1.2, 50.0)
    behind = basin.evolve(eta, before, 1.2, 50.0, direction=-1)
    stages = behind[::-1] + ahead[1:]
    times = sea_t + 24.0 * (np.arange(len(stages)) - (len(behind) - 1))
    flow = np.stack([np.stack([surface_flow(soften(stage, wet, lat, km), wet, lat) for km in SOFT]) for stage in stages])
    return times, flow, stages[int(np.flatnonzero(times >= 0)[0])], wet
