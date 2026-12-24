import numpy as np
from scipy.fft import dst, idst
from scipy.ndimage import gaussian_filter

from inputs import Field

EARTH_M = 6371008.8
ROTATION = 7.292115e-5
GRAVITY = 9.81
HALF_DAY = 43200.0
FORECAST_STEPS = 21
GRID_NOISE_DAMPING = 4.0 / 86400.0


def fill_land(height):
    known = np.isfinite(height)
    weight = known.astype(float)
    value = np.where(known, height, 0.0)
    filled, missing = value.copy(), ~known
    for width in (1, 2, 4, 8, 16, 32):
        total, share = gaussian_filter(value, width), gaussian_filter(weight, width)
        ready = missing & (share > 1e-3)
        filled[ready] = total[ready] / share[ready]
        missing &= ~ready
    filled[missing] = np.nanmean(height)
    return filled


class EddyModel:
    def __init__(self, lat, lon, wave_speed, stride=2):
        self.stride = stride
        self.lat, self.lon = lat[::stride], lon[::stride]
        angle = np.deg2rad(self.lat)
        self.coriolis = 2 * ROTATION * np.sin(angle)
        self.beta = 2 * ROTATION * np.cos(angle) / EARTH_M
        self.dy = np.deg2rad(self.lat[1] - self.lat[0]) * EARTH_M
        self.dx = np.deg2rad(self.lon[1] - self.lon[0]) * EARTH_M * np.cos(angle)
        rows, columns = len(self.lat), len(self.lon)
        waves = 2 - 2 * np.cos(np.pi * np.arange(1, columns - 1) / (columns - 1))
        self.couple = 1 / self.dy ** 2
        stretch = (self.coriolis / wave_speed) ** 2
        diagonal = -(waves[None] / self.dx[1:-1, None] ** 2 + 2 * self.couple + stretch[1:-1, None])
        self.pivot, self.upper = np.zeros_like(diagonal), np.zeros_like(diagonal)
        self.pivot[0] = 1 / diagonal[0]
        self.upper[0] = self.couple * self.pivot[0]
        for j in range(1, rows - 2):
            self.pivot[j] = 1 / (diagonal[j] - self.couple * self.upper[j - 1])
            self.upper[j] = self.couple * self.pivot[j]
        edge = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 6, 0, 1)
        self.taper = edge(rows)[:, None] * edge(columns)[None]

    def smooth(self, height, kilometres, spacing=1):
        middle = self.dx[len(self.dx) // 2]
        return gaussian_filter(height, [kilometres * 1e3 * spacing / self.dy, kilometres * 1e3 * spacing / middle])

    def coarse(self, height, kilometres):
        return self.smooth(height, kilometres, self.stride)[::self.stride, ::self.stride]

    def east(self, a):
        out = np.zeros_like(a)
        out[:, 2:-2] = (8 * (a[:, 3:-1] - a[:, 1:-3]) - (a[:, 4:] - a[:, :-4])) / 12
        return out / self.dx[:, None]

    def north(self, a):
        out = np.zeros_like(a)
        out[2:-2] = (8 * (a[3:-1] - a[1:-3]) - (a[4:] - a[:-4])) / 12
        return out / self.dy

    def curvature(self, a):
        out = np.zeros_like(a)
        out[1:-1, 1:-1] = ((a[1:-1, 2:] + a[1:-1, :-2] - 2 * a[1:-1, 1:-1]) / self.dx[1:-1, None] ** 2
                           + (a[2:, 1:-1] + a[:-2, 1:-1] - 2 * a[1:-1, 1:-1]) * self.couple)
        return out

    def roughness(self, a):
        out = np.zeros_like(a)
        out[:, 2:-2] = a[:, 4:] + a[:, :-4] - 4 * (a[:, 3:-1] + a[:, 1:-3]) + 6 * a[:, 2:-2]
        out[2:-2] += a[4:] + a[:-4] - 4 * (a[3:-1] + a[1:-3]) + 6 * a[2:-2]
        return out / 16

    def invert(self, source):
        right = dst(source[1:-1, 1:-1], type=1, axis=1)
        solved = np.empty_like(right)
        solved[0] = right[0] * self.pivot[0]
        for j in range(1, len(right)):
            solved[j] = (right[j] - self.couple * solved[j - 1]) * self.pivot[j]
        for j in range(len(right) - 2, -1, -1):
            solved[j] -= self.upper[j] * solved[j + 1]
        out = np.zeros_like(source)
        out[1:-1, 1:-1] = idst(solved, type=1, axis=1)
        return out

    def velocity(self, height):
        factor = GRAVITY / self.coriolis[:, None]
        return np.stack([-factor * self.north(height), factor * self.east(height)])

    def tendency(self, height):
        u, v = self.velocity(height)
        spin = self.curvature(height)
        source = -(u * self.east(spin) + v * self.north(spin)) - self.beta[:, None] * self.east(height)
        return self.invert(source * self.taper)

    def stable_step(self, height, longest=3600.0, courant=0.3):
        u, v = self.velocity(height)
        rate = (np.abs(u) / self.dx[:, None] + np.abs(v) / self.dy).max()
        return min(longest, courant / max(rate, 1e-9))

    def evolve(self, height, outputs, direction=1, spacing=HALF_DAY):
        per_output = max(int(np.ceil(spacing / self.stable_step(height) - 1e-9)), 1)
        step, older, old, out = direction * spacing / per_output, None, None, []
        for k in range(outputs * per_output):
            now = self.tendency(height)
            if old is None:
                rate = self.tendency(height + step / 2 * now)
            elif older is None:
                rate = 1.5 * now - 0.5 * old
            else:
                rate = (23 * now - 16 * old + 5 * older) / 12
            height = height + step * rate - abs(step) * GRID_NOISE_DAMPING * self.roughness(height)
            older, old = old, now
            if (k + 1) % per_output == 0:
                out.append(height)
        return out


class Currents:
    def __init__(self, snapshots, cutoff, smoothing, wave_speed, core=20.0, energy_scale=220.0):
        self.empty, self.correction = not snapshots, None
        if self.empty:
            return
        times = sorted(snapshots)
        lat, lon = snapshots[times[-1]][1:]
        model = EddyModel(lat, lon, wave_speed)
        full = [fill_land(snapshots[t][0]) for t in times]
        heights = [model.coarse(h, core) for h in full]
        behind = max(int(np.ceil((times[0] - cutoff) / HALF_DAY + 15.2)), 1)
        past = model.evolve(heights[0], behind, -1)
        wait = cutoff - times[-1]
        self.model, self.present = model, model.evolve(heights[-1], 1, 1, wait)[0] if wait > 60 else heights[-1]
        self.future = model.evolve(self.present, FORECAST_STEPS)
        known = len(times) - (wait <= 60)
        stamps = ([times[0] - HALF_DAY * (k + 1) for k in range(behind)][::-1] + times[:known]
                  + [cutoff + HALF_DAY * k for k in range(FORECAST_STEPS + 1)])
        extra = np.sqrt(max(smoothing ** 2 - core ** 2, 0.0))
        series = past[::-1] + heights[:known] + [self.present] + self.future
        if extra > 1:
            series = [model.smooth(h, extra) for h in series]
        box = self.box = (model.lat[0], model.lat[1] - model.lat[0], model.lon[0], model.lon[1] - model.lon[0])
        self.flow = Field(stamps, np.stack([model.velocity(h) for h in series]).astype(np.float32), *box)
        speed = (model.velocity(model.coarse(np.mean(full, axis=0), 10.0)) ** 2).sum(0)
        self.energy_field = Field([0.0], np.stack([model.smooth(speed, energy_scale), np.zeros_like(speed)])[None], *box)

    def at(self, time, lat, lon):
        return np.zeros(np.shape(lat), complex) if self.empty else self.flow.at(time, lat, lon)

    def along(self, times, lat, lon):
        return np.zeros(np.shape(lat), complex) if self.empty else self.flow.along(times, lat, lon)

    def shift(self, time, lat, lon):
        return 0.0 if self.correction is None else self.correction.at(time, lat, lon)

    def energy(self, lat, lon):
        return np.full(np.shape(lat), 0.08) if self.empty else np.maximum(self.energy_field.at(0.0, lat, lon).real, 1e-4)
