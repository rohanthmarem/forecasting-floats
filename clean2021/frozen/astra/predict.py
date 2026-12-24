import csv
import os
import sys
from pathlib import Path
from typing import NamedTuple

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

RAD = np.pi / 180
KM = RAD * 6371.0088
OMEGA = 2 * np.pi / 23.93447
STEP = 3
BLOCK = 4
PASSES = 8


def local(delta, latitude):
    return (delta.real * np.cos(latitude * RAD) + 1j * delta.imag) * KM


def geographic(delta, latitude):
    return (delta.real / np.maximum(np.cos(latitude * RAD), .15) + 1j * delta.imag) / KM


def coordinates(x, count):
    x = np.clip(x, 0, count - 1)
    index = np.minimum(x.astype(int), count - 2)
    return index, x - index


def bilinear(field, x, y):
    j, a = coordinates(x, field.shape[-1])
    i, b = coordinates(y, field.shape[-2])
    return ((1 - b) * ((1 - a) * field[..., i, j] + a * field[..., i, j + 1])
            + b * ((1 - a) * field[..., i + 1, j] + a * field[..., i + 1, j + 1]))


def weather_sample(times, field, t, position):
    x, y = (position.real + 86) * 2, (position.imag - 14) * 2
    k, dt = coordinates(np.interp(t, times, np.arange(len(times))), len(times))
    j, dx = coordinates(x, field.shape[-1])
    i, dy = coordinates(y, field.shape[-2])

    def gather(n):
        return ((1 - dy) * ((1 - dx) * field[n, i, j] + dx * field[n, i, j + 1])
                + dy * ((1 - dx) * field[n, i + 1, j] + dx * field[n, i + 1, j + 1]))

    return (1 - dt) * gather(k) + dt * gather(k + 1)


class Weather:
    def __init__(self, folder, cutoff):
        self.gfs = self.load_wind(folder / 'wind', cutoff, 'gfs')
        self.gefs = self.load_wind(folder / 'wind', cutoff, 'gefs')
        self.cutoff = cutoff

    @staticmethod
    def load_wind(folder, cutoff, model):
        values = {}
        for path in sorted(folder.glob(model + '_*.npz')):
            with np.load(path) as archive:
                time = (float(archive['valid']) - cutoff) / 3600
                u, v = archive['wind']
                values[time] = u + 1j * v
        times = np.array(sorted(values))
        return times, np.nan_to_num(np.stack([values[t] for t in times]))

    def wind(self, t, z, ensemble=.78):
        gfs = weather_sample(*self.gfs, t, z)
        gefs = weather_sample(*self.gefs, t, z)
        weight = ensemble * np.clip(.15 + t / 180, 0, 1)
        return gfs + weight * (gefs - gfs)


class Ocean:
    def __init__(self, folder, cutoff):
        times, sea = [], []
        for path in sorted((folder / 'sea').glob('*.npz')):
            with np.load(path) as archive:
                times.append((float(archive['valid']) - cutoff) / 3600)
                self.lat, self.lon = archive['lat'], archive['lon']
                sea.append(archive['surf_el'])
        self.times = np.array(times)
        self.height = np.array(sea, dtype=float) / 1000
        missing_cells = self.height < -10
        self.land = np.all(missing_cells, axis=0).astype(float)
        previous = None
        for h, missing in zip(self.height, missing_cells):
            if missing.any():
                if previous is None or not np.array_equal(previous, missing):
                    nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
                    previous = missing
                h[missing] = h[tuple(nearest[:, missing])]
        self.dx = self.lon[1] - self.lon[0]
        self.dy = self.lat[1] - self.lat[0]
        self.xkm = KM * self.dx * np.cos(self.lat[:, None] * RAD)
        self.ykm = KM * self.dy
        self.maps = {}
        weights = np.exp((self.times - self.times.max()) / 48)
        self.origin = np.average(self.times, weights=weights)
        self.phase = self.phase_velocity()
        self.mean_height = np.average(self.height, axis=0, weights=weights)

    def grid(self, z):
        return (z.real - self.lon[0]) / self.dx, (z.imag - self.lat[0]) / self.dy

    def gradient(self, field):
        north, east = np.gradient(field, axis=(-2, -1))
        return east / self.xkm, north / self.ykm

    def current(self, sigma):
        if sigma not in self.maps:
            east, north = self.gradient(gaussian_filter(self.mean_height, sigma))
            f = 2 * OMEGA * np.sin(self.lat[:, None] * RAD)
            self.maps[sigma] = (1j * east - north) * (9.81 * 3.6 / f)
        return self.maps[sigma]

    def phase_velocity(self):
        seconds = (self.times[-1] - self.times[0]) * 3600
        h = gaussian_filter(self.height[[0, -1]], (0, 2, 2))
        east, north = self.gradient(h)
        slope = east + 1j * north
        change = (slope[0] - slope[1]) * (1000 / seconds)
        x, y = self.gradient(slope.mean(axis=0))

        def moment(u, v):
            return gaussian_filter((u * v.conj()).real, 6)

        a, b, c = moment(x, x), moment(x, y), moment(y, y)
        u, v = moment(x, change), moment(y, change)
        penalty = .18 * (a + c) + 1e-12
        a += penalty
        c += penalty
        motion = (c * u - b * v + 1j * (a * v - b * u)) / (a * c - b * b)
        return motion / np.maximum(1, np.abs(motion) / .32)

    def sample(self, field, z):
        return bilinear(field, *self.grid(z))

    def land_fraction(self, z):
        x, y = self.grid(z)
        inside = (x >= 0) & (x <= len(self.lon) - 1) & (y >= 0) & (y <= len(self.lat) - 1)
        return np.where(inside, bilinear(self.land, x, y), 0.)

    def stop_at_coast(self, start, path):
        land = self.land_fraction(path) > .55
        crossings = land & np.column_stack((land[:, 1:], land[:, -1]))
        rows = np.flatnonzero(crossings.any(1) & (self.land_fraction(start) < .45))
        if len(rows):
            step = np.argmax(crossings[rows], axis=1)
            water = np.column_stack((start, path))[rows, step]
            shore = path[rows, step]
            for _ in range(7):
                midpoint = .5 * (water + shore)
                dry = self.land_fraction(midpoint) > .55
                water = np.where(dry, water, midpoint)
                shore = np.where(dry, midpoint, shore)
            for row, j, point in zip(rows, step, water):
                path[row, j:] = point
        return path


def read_case(path):
    cutoff = int((path / 'cutoff.txt').read_text())
    data = {}
    with (path / 'history.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            t = (float(row['epoch']) - cutoff) / 3600
            z = complex(float(row['longitude']), float(row['latitude']))
            if np.isfinite(z) and t <= 0:
                data.setdefault(row['buoy'], {})[t] = z
    with (path / 'targets.csv').open(newline='') as handle:
        targets = [(row['buoy'], int(row['day']), (float(row['epoch']) - cutoff) / 3600)
                   for row in csv.DictReader(handle)]
    names = list(dict.fromkeys(row[0] for row in targets))
    tracks = []
    for name in names:
        times, points = zip(*sorted(data[name].items()))
        tracks.append((np.array(times), np.array(points)))
    return cutoff, names, tracks, targets


def observation(t, z, count):
    if len(t) > 2:
        speed = np.abs(local(np.diff(z), z[:-1].imag)) / (3.6 * np.diff(t))
        spikes = (speed[1:] > 3.5) & (speed[:-1] > 3.5)
        keep = np.r_[True, ~spikes, True]
        t, z = t[keep], z[keep]
    edges = t[-1] + np.arange(-count, 1) * STEP
    left = np.maximum(edges[:-1], t[0])
    right = edges[1:]
    length = np.clip(right - left, 0, STEP)
    center = right - length / 2
    mid = np.interp(center, t, z)
    delta = np.diff(np.interp(edges, t, z))
    velocity = local(delta, mid.imag) / (3.6 * np.maximum(length, .25))
    valid = (length >= .25) & (np.abs(velocity) < 4)
    coverage = np.zeros(count)
    if len(t) > 1:
        indices = np.clip(np.searchsorted(t, center), 1, len(t) - 1)
        gap = t[indices] - t[indices - 1]
        coverage = np.minimum(1., length / STEP) * np.minimum(1., 3 / gap) ** 2
        valid &= gap <= 12
    stationary = False
    recent = z[t >= t[-1] - 12]
    if len(recent) >= 5 and t[-1] - t[-len(recent)] >= 5:
        stationary = np.max(np.abs(local(recent - recent[-1], recent[-1].imag))) <= .09
    return mid, center, velocity, np.where(valid, coverage, 0.), stationary


def future_grid(start, targets):
    nodes = [start[:, None]]
    ends = []
    count = 0
    previous = 0
    for target in targets:
        intervals = max(1, round((target - previous) / STEP))
        previous = target
        width = np.linspace(0, 1, intervals + 1)[None, 1:]
        nodes.append(nodes[-1][:, -1:] * (1 - width) + width * target)
        count += intervals
        ends.append(count - 1)
    nodes = np.concatenate(nodes, axis=1)
    return .5 * (nodes[:, :-1] + nodes[:, 1:]), np.diff(nodes), ends


class Observations:
    def __init__(self, tracks, weather, ocean, targets, hours=120):
        self.ocean = ocean
        self.weather = weather
        self.last = np.array([z[-1] for t, z in tracks])
        self.end = np.array([t[-1] for t, z in tracks])
        measurements = [observation(t, z, hours // STEP) for t, z in tracks]
        self.z, self.t, self.v, self.quality, self.still = map(np.stack, zip(*measurements))
        self.wind = weather_sample(*weather.gfs, self.t, self.z)
        self.freq = 2 * OMEGA * np.sin(self.last.imag * RAD)
        self.future, self.dt, self.ends = future_grid(self.end, targets)
        self.lat = self.last.imag[:, None]
        self.flow = ocean.sample(ocean.phase, self.last)[:, None]
        self.broad = ocean.sample(ocean.current(12), self.last)[:, None]


def integrate(start, speed, dt):
    delta = speed * dt * 3.6
    mid_latitude = start.imag + (delta.imag.cumsum(1) - .5 * delta.imag) / KM
    return start + geographic(delta, mid_latitude).cumsum(1)


def blocks(count):
    for first in range(0, count, BLOCK):
        yield slice(first, first + BLOCK)


class Model(NamedTuple):
    smoothing: float = 3.0
    ocean_gain: complex = .61 - .02j
    past_gain: complex = .55 - .01j
    wind_gain: complex = .0235 - .0085j
    fading: float = 410
    length: float = 47
    lifetime: float = 108
    temporal: float = .23
    ensemble: float = .73
    optical: float = .44
    spin: float = .0027
    slip_sd: float = .0033
    ocean_sd: float = .125
    residual: float = .117
    variability: float = .047
    width: float = .32


class Flow:
    def __init__(self, ob, model):
        self.ob = ob
        self.model = model
        self.field = ob.ocean.current(model.smoothing)
        self.wide = ob.ocean.current(6)
        rossby = np.minimum(2, (.5 / np.sin(ob.lat * RAD)) ** 2)
        self.motion = -.01 - .016 * rossby + .135 * ob.broad + model.optical * ob.flow

    def shift(self, time):
        h = time - self.ob.ocean.origin
        return 3.6 * (self.motion * h + self.ob.flow * 24 * np.tanh(h / 60))

    def coordinates(self, z, time):
        return (local(z - self.ob.last[:, None], self.ob.lat) - .72 * self.shift(time)
                + .28 * .035 * 3.6 * time)

    def velocity(self, z, time, shift=None):
        if shift is None:
            shift = self.shift(time)
        point = z - geographic(shift, z.imag)
        grid = self.ob.ocean.grid(point)
        value = bilinear(self.field, *grid)
        weight = self.model.width * np.clip((abs(time - self.ob.ocean.origin) - 24) / 160, 0, 1)
        return value + weight * (1.22 * bilinear(self.wide, *grid) - value)


def wind_response(ob, model, wind, z, time, dt, initial=None):
    decay = 1 / 36 + 1j * ob.freq[:, None]
    factor = np.exp(-decay * dt)
    equilibrium = wind / decay
    previous = equilibrium[:, 0] if initial is None else initial
    transient = np.empty_like(wind)
    for j in range(wind.shape[1]):
        a = factor[:, min(j, factor.shape[1] - 1)]
        diff = previous - equilibrium[:, j]
        transient[:, j] = diff * (1 - a)
        previous = equilibrium[:, j] + diff * a
    transient /= decay * dt
    hour = ob.weather.cutoff / 3600 % 24 + time + z.real / 15
    phase = np.exp(-1j * (hour - 12) * np.pi / 12)
    diurnal = (.00075 + .0001j) * phase - (.00011 + .00055j) * phase.conj()
    diurnal += (.000285 + .00015j) * phase ** 2
    velocity = (model.wind_gain + diurnal) * wind + (model.spin + .00025j) * transient
    return velocity, transient, previous


def daily_mean(x, weights):
    span = 24 // STEP
    shape = (len(x), -1, span)
    mass = weights.reshape(shape).sum(2)
    total = (x * weights).reshape(shape).sum(2)
    return total / np.maximum(mass, 1e-8)


def weighted_mean(x, weights):
    return (x * weights).sum(1) / np.maximum(weights.sum(1), 1e-8)


def magnitude(x, weights):
    return np.sqrt(weighted_mean(abs(x) ** 2, weights))


def scales(ob, model, residual, water, current):
    quality = ob.quality
    weight = quality.reshape(len(quality), -1, 24 // STEP).mean(2)
    daily = daily_mean(residual, quality)
    averaged = daily_mean(water, quality)
    rms = magnitude(daily, weight)
    spread = magnitude(daily - weighted_mean(daily, weight)[:, None], weight)
    strength = .42 * magnitude(averaged, weight) + .28 * magnitude(current, quality) + .3 * rms
    fast = residual - np.repeat(daily, 24 // STEP, axis=1)

    def oscillation(frequency):
        signal = fast * np.exp(1j * ob.t * frequency)
        return weighted_mean(abs(daily_mean(signal, quality)), weight)

    inertial = oscillation(ob.freq[:, None])
    tidal = oscillation(2 * np.pi / 12.42)
    reliable = np.clip((weight.sum(1) - .5) / 2, 0, 1)
    base = np.maximum(.10, magnitude(current, quality))
    spread = reliable * spread + (1 - reliable) * (.045 + .28 * base)
    rms = reliable * rms + (1 - reliable) * (.065 + .43 * base)
    strength = reliable * strength + (1 - reliable) * (.065 + .65 * base)
    inertial = reliable * inertial + (1 - reliable) * .073
    tidal = reliable * tidal + (1 - reliable) * .052
    return [a[:, None, None] for a in (
        model.residual * np.clip((rms / .125) ** .6, .62, 4),
        62 * np.clip((.18 / np.maximum(.02, strength)) ** .7, .25, 1.4),
        model.variability * np.clip((spread / .085) ** .76, .5, 4),
        .085 * np.clip((inertial / .073) ** .48, .5, 2.2),
        .049 * np.clip((tidal / .052) ** .5, .55, 2.5)
    )]


def matern(x):
    return (1 + x) * np.exp(-x)


def temporal_covariance(lag, ob, model, parameters):
    current, duration, variation, inertial, tidal = parameters
    distance = abs(lag)

    def oscillation(hours, omega):
        return np.exp(-distance / hours - 1j * omega * lag)

    k = inertial ** 2 * oscillation(53, 1.045 * ob.freq[:, None, None])
    k += tidal ** 2 * (oscillation(88, 2 * np.pi / 12.42) + .18 * oscillation(72, -2 * np.pi / 12.42)
                        + .35 * oscillation(62, 2 * np.pi / 12))
    k += .025 ** 2 * oscillation(140, 2 * np.pi / 24)
    k += variation ** 2 * matern(np.sqrt(3) * distance / 11) * np.exp(-.04j * lag)
    k += current ** 2 * model.temporal * matern(np.sqrt(3) * distance / duration) * np.exp(-.003j * lag)
    return k


def spatial_covariance(delta, lag, model, parameters):
    direction = delta / model.length
    norm = abs(direction) ** 2
    k = parameters[0] ** 2 * (1 - model.temporal) * np.exp(-.5 * norm)
    k *= matern(np.sqrt(3) * abs(lag) / model.lifetime)
    return k * (1 - .5 * norm), k * .5 * direction ** 2


def condition(k, pseudo, observations):
    east = np.concatenate(((k + pseudo).real, (pseudo - k).imag), axis=2)
    north = np.concatenate(((k + pseudo).imag, (k - pseudo).real), axis=2)
    matrix = np.concatenate((east, north), axis=1)
    rhs = np.concatenate((observations.real, observations.imag), axis=1)
    solved = np.linalg.solve(matrix, rhs[..., None])[..., 0]
    n = observations.shape[1]
    return solved[:, :n] + 1j * solved[:, n:]


def sea_weight(times, model):
    return np.exp(-times / model.fading) * (1 - .14 / (1 + np.exp((94 - times) / 26)))


def forecast(ob, model):
    flow = Flow(ob, model)
    past = flow.velocity(ob.z, ob.t)
    wind, spin, initial = wind_response(ob, model, ob.wind, ob.z, ob.t, STEP)
    water = ob.v - wind
    residual = water - model.past_gain * past
    parameters = scales(ob, model, residual, water, past)
    x = flow.coordinates(ob.z, ob.t)
    lag = ob.t[:, :, None] - ob.t[:, None, :]
    k, pseudo = spatial_covariance(x[:, :, None] - x[:, None, :], lag, model, parameters)
    k = k + temporal_covariance(lag, ob, model, parameters)
    noise = .028 ** 2 + .006 * (1 / np.maximum(ob.quality, .01) - 1)
    diagonal = np.arange(k.shape[1])
    k[:, diagonal, diagonal] += noise
    features = (model.slip_sd * ob.wind, model.ocean_sd * past, .001 * spin)
    for feature in features:
        k += feature[:, :, None] * feature.conj()[:, None, :]
    valid = ob.quality > 0
    mask = valid[:, :, None] & valid[:, None, :]
    k = np.where(mask, k, 0)
    k[:, diagonal, diagonal] += ~valid
    coeff = condition(k, np.where(mask, pseudo, 0), np.where(valid, residual, 0))
    slip, gain, transient = [(feature.conj() * coeff).sum(1)[:, None] for feature in features]
    times = ob.future
    delta = times[:, :, None] - ob.t[:, None, :]
    offset = (temporal_covariance(delta, ob, model, parameters) @ coeff[..., None])[..., 0]
    sea_scale = (model.ocean_gain + model.ocean_sd * gain) * sea_weight(times, model)
    recent = weighted_mean(water[:, -2:], ob.quality[:, -2:])
    mapped = weighted_mean(past[:, -4:], ob.quality[:, -4:])
    offset -= 1j * (.023 * mapped + .009 * recent)[:, None]
    velocity = weighted_mean(ob.v[:, -8:], ob.quality[:, -8:])[:, None]
    start = ob.last[:, None]
    positions = []
    for part in blocks(times.shape[1]):
        t = times[:, part]
        dt = ob.dt[:, part]
        track = integrate(start, velocity, dt)
        for _ in range(PASSES):
            mid = (np.column_stack((start, track[:, :-1])) + track) * .5
            air = ob.weather.wind(t, mid, model.ensemble)
            forced, rotation, state = wind_response(ob, model, air, mid, t, dt, initial)
            forced += air * model.slip_sd * slip + rotation * .001 * transient
            sea = flow.velocity(mid, t)
            dx = flow.coordinates(mid, t)[:, :, None] - x[:, None, :]
            k, pseudo = spatial_covariance(dx, delta[:, part], model, parameters)
            correction = (k @ coeff[..., None] + pseudo @ coeff.conj()[..., None])[..., 0]
            speed = forced + sea_scale[:, part] * sea + offset[:, part] + correction
            speed /= np.maximum(1, abs(speed) / 4)
            track = integrate(start, speed, dt)
        positions.append(track)
        start, velocity, initial = track[:, -1:], speed[:, -1:], state
    return np.concatenate(positions, axis=1)


def spread_speed(ob, model):
    q = ob.quality
    daily = daily_mean(ob.v - model.wind_gain * ob.wind, q)
    weights = q.reshape(len(q), -1, 24 // STEP).mean(2)
    variation = magnitude(daily - weighted_mean(daily, weights)[:, None], weights)
    size = weighted_mean(abs(ob.v), q)
    history = np.clip(weights.sum(1) / 2, 0, 1)
    ocean = abs(ob.ocean.sample(ob.ocean.current(3), ob.last))
    scale = history * (.043 + .13 * size + .13 * variation) + (1 - history) * (.075 + .25 * ocean)
    return np.minimum(scale, .36)


def ensemble_path(ob, model):
    central = forecast(ob, model)
    mid = (np.column_stack((ob.last, central[:, :-1])) + central) * .5
    flow = Flow(ob, model)
    times = ob.future[:, None, :]
    wind = ob.weather.wind(ob.future, mid, model.ensemble)
    current = flow.velocity(mid, ob.future)
    shift = flow.shift(ob.future)[:, None, :]
    strength = model.ocean_gain * sea_weight(times, model)
    angles = np.exp(2j * np.pi * np.arange(12) / 12)
    error = spread_speed(ob, model)[:, None, None] * angles[None, :, None]
    start = np.zeros_like(error)
    increments = []
    for part in blocks(times.shape[-1]):
        dt = ob.dt[:, None, part] * 3.6
        t = times[:, :, part]
        reference = mid[:, None, part]
        delta = error * dt
        for _ in range(PASSES):
            offset = start + delta.cumsum(-1) - .5 * delta
            trial = reference + geographic(offset, reference.imag)
            sea = flow.velocity(trial, t, shift[:, :, part])
            air = ob.weather.wind(t, trial, model.ensemble)
            change = strength[:, :, part] * (sea - current[:, None, part])
            change += model.wind_gain * (air - wind[:, None, part])
            delta = dt * (error + change)
        start = start + delta.sum(-1, keepdims=True)
        increments.append(delta.mean(axis=1))
    deviation = geographic(np.concatenate(increments, axis=1).cumsum(1), mid.imag)
    lead = np.maximum(ob.future, 0)
    return central + lead / (lead + 48) * deviation


MODELS = (
    (.5, 96, Model()),
    (.4, 120, Model(smoothing=2.4, ocean_gain=.67 - .025j, past_gain=.62 - .01j,
                    temporal=.11, width=.65, slip_sd=.0028, spin=.003, ensemble=.85)),
    (.1, 72, Model(smoothing=4.6, ocean_gain=.57 - .015j, past_gain=.49 - .01j,
                   length=55, lifetime=116, temporal=.37, fading=440, slip_sd=.004,
                   ocean_sd=.15, ensemble=.55, wind_gain=.0245 - .009j)),
)


def predict(tracks, weather, ocean, targets):
    forecasts = []
    for weight, hours, model in MODELS:
        ob = Observations(tracks, weather, ocean, targets, hours)
        path = ensemble_path(ob, model)
        forecasts.append(weight * path)
    blended = sum(forecasts)
    blended[ob.still] = ob.last[ob.still, None]
    path = ocean.stop_at_coast(ob.last, blended)
    return path[:, ob.ends]


def main(source, output):
    cutoff, names, tracks, rows = read_case(source)
    times = sorted({t for _, _, t in rows})
    weather = Weather(source / 'forcing', cutoff)
    ocean = Ocean(source / 'forcing', cutoff)
    points = {}
    for start in range(0, len(names), 48):
        group = tracks[start:start + 48]
        positions = predict(group, weather, ocean, times)
        for name, path in zip(names[start:], positions):
            points[name] = dict(zip(times, path))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'point.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('buoy', 'day', 'latitude', 'longitude'))
        for name, day, t in rows:
            point = points[name][t]
            latitude = min(90., max(-90., point.imag))
            longitude = (point.real + 180) % 360 - 180
            writer.writerow((name, day, f'{latitude:.8f}', f'{longitude:.8f}'))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
