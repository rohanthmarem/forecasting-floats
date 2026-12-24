from types import SimpleNamespace

import numpy as np
from ocean import KM, RAD, currents, limit, sample, sea_indices, smooth_ssh, to_geo
from scipy import ndimage
from vorticity import tendency


def motion(field, lat):
    def inner(x, y):
        return ndimage.uniform_filter((x.conj() * y).real, size=29, mode="reflect")

    north, east = np.gradient(field.mean(axis=0))
    north /= KM * 0.08
    east /= KM * 0.08 * np.cos(lat[:, None] * RAD)
    change = (field[-1] - field[0]) / 2
    xx, yy, xy = inner(east, east), inner(north, north), inner(east, north)
    xt, yt = inner(east, change), inner(north, change)
    penalty = 0.04 * (xx + yy) + 1.0e-14
    xx += penalty
    yy += penalty
    det = xx * yy - xy * xy
    return limit((xy * yt - xt * yy + 1j * (xy * xt - yt * xx)) / det, 28)


def flow_scale(f, current):
    padded = np.pad(current, 3, mode="edge")
    east = (padded[3:-3, 6:] - padded[3:-3, :-6]) / np.cos(f.slat[:, None] * RAD)
    north = padded[6:, 3:-3] - padded[:-6, 3:-3]
    strain = (east.real - north.imag) + 1j * (east.imag + north.real)
    relative = 0.70 * np.log(5 + abs(current)) - np.log(3 + (25 / (6 * 0.08 * KM)) * abs(strain))
    return np.exp(0.34 * relative).astype(np.float32)


def tide_filter(f, heights, wet, reference):
    available = wet & (reference > -10)
    change = 0.5 * (heights[-1] - heights[0])
    curvature = heights[-1] + heights[0] - 2 * heights[1]
    anomaly = heights.mean(axis=0) - reference - 0.10 * change

    def smooth(field, width):
        return smooth_ssh(width, np.where(available, field, -30.0))

    broad = smooth(anomaly, 26)
    trend = smooth(change, 23)
    flow = currents(f, broad)
    daily = abs(currents(f, smooth(change, 12))) ** 2
    second = abs(currents(f, smooth(curvature, 12))) ** 2
    activity = np.sqrt(np.maximum(0, ndimage.uniform_filter(daily + 0.6 * second, 19)))
    distance = ndimage.distance_transform_edt(wet)
    shelf = np.clip((37.0 - distance) / 22, 0.0, 1.0)
    weight = np.clip((activity - 2.5) / 4, 0.0, 1.0) * shelf
    correction = flow + weight * (currents(f, smooth(anomaly, 12)) - flow)
    tide = broad + np.arange(-1, 2)[:, None, None] * trend
    return correction, tide


def current_maps(f, weights):
    heights = f.ssh.astype(float) * 0.001
    z = f.ssh.mean(axis=0) * 0.001
    wet = f.ssh.min(axis=0) > -10000
    if f.tidal:
        correction, tide = tide_filter(f, heights, wet, weights["reference"].astype(float) * 0.001)
    else:
        correction = tide = 0.0
    grids = {}
    for width in [2, 4, 5, 6, 8, 13]:
        grids[width] = (currents(f, smooth_ssh(width, z)) - correction).astype(np.complex64)
    surface = np.stack([smooth_ssh(3, x) for x in heights]) - tide
    background = ndimage.gaussian_filter(surface, (0.0, 13.0, 13.0), mode="reflect", truncate=3.2)
    velocity = np.stack([currents(f, x) for x in surface])
    displacement = 0.55 * motion(velocity, f.slat) + 0.45 * motion(surface - background, f.slat)
    grids["phase"] = displacement.astype(np.complex64)
    grids["scale"] = flow_scale(f, grids[4])
    grids["tendency"] = tendency(f, wet, grids[4])
    return SimpleNamespace(grids=grids, slat=f.slat, slon=f.slon, wet=wet)


def local_field(h, sea, name, z):
    ref = h.ref.reshape((-1,) + (1,) * (z.ndim - 1))
    loc = to_geo(z, ref)
    ij = sea_indices(sea, loc)
    return sample(sea.grids[name], *ij)


def eddy_scale(h, sea, center, loc):
    factor = local_field(h, sea, "scale", loc)
    return np.clip(factor / center, 0.58, 1.73)


def evolving_current(h, sea, mid, location, width, t):
    base = local_field(h, sea, width, location)
    rate = local_field(h, sea, "tendency", 0.5 * (mid + location))
    return base + limit(rate * (0.56 * (t + 0.8) * np.exp(-t / 10)), 5.0)


def phase_velocity(h, sea):
    base = np.interp(h.lat, [20, 26, 34, 42, 50], [-4.5, -3.0, -2.1, -1.1, -0.5])
    mean = local_field(h, sea, 13, h.xy[:, -1])
    phase = limit(local_field(h, sea, "phase", h.xy[:, -1]), 16.0)
    return 0.65 * (base + 0.13 * limit(mean, 22.0)) + 0.35 * phase
