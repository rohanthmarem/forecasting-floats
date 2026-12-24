import dynamics
import numpy as np
import regional
from ocean import limit, sample
from scipy.fft import dctn, idctn
from sea import eddy_scale, local_field
from vorticity import ocean_parameters

STEP = 14.0
RADIUS = 16


def cutoff_current(h, sea, state, residual, context, positions):
    data = dynamics.packed(residual)
    alpha = 0.5 * dynamics.vector((state.inverse @ data[:, :, None])[:, :, 0])
    if context is not None:
        alpha += context.correction
    alpha = (alpha * state.scale)[:, None]
    center = state.center[:, :, None]
    current = np.zeros_like(positions)
    for row in range(positions.shape[1]):
        z = positions[:, row]
        delta = z[:, :, None] - state.x[:, None]
        c, p = dynamics.spatial_covariance(h, delta, -regional.TIMES, state.speed)[0]
        difference = np.sum(c * alpha + p * alpha.conj(), axis=-1)
        difference *= state.amp[:, :1]
        if context is not None:
            regional.update(context, z, 0.0, difference)
        current[:, row] = difference
    return current * eddy_scale(h, sea, center, positions)


def gradient(field):
    north, east = np.gradient(field, STEP, axis=(1, 2))
    return east, north


def advection(flow, field):
    east, north = gradient(field)
    return flow.real * east + flow.imag * north


def transport(flow, beta):
    east, north = gradient(flow)
    curl = east.imag - north.real
    return advection(flow, curl) + beta * flow.imag


def current_interaction(h, sea, state, residual, context):
    half = np.arange(-RADIUS, RADIUS + 1)
    grid = STEP * (half + 1j * half[:, None])
    z = np.broadcast_to(grid, (len(h.ref), *grid.shape))
    base = 0.8 * limit(local_field(h, sea, 4, z - state.phase[:, None, None]), 110.0)
    anomaly = cutoff_current(h, sea, state, residual, context, z)
    beta, radius_squared = ocean_parameters(h.lat[:, None, None])
    source = transport(base + anomaly, beta) - transport(base, beta)
    edge = RADIUS + 0.5 - np.maximum(abs(grid.real), abs(grid.imag)) / STEP
    mask = np.clip(edge / 4, 0.0, 1.0)
    modes = 2 - 2 * np.cos(np.pi * np.arange(len(half)) / len(half))
    divisor = (modes + modes[:, None]) / STEP**2 + 1 / radius_squared
    spectrum = dctn(source * mask, axes=(1, 2))
    stream = idctn(spectrum / divisor, axes=(1, 2))
    east, north = gradient(stream)
    translation = advection(state.speed[:, None, None], anomaly)
    return (-north + 1j * east + translation) * mask


def adjustment(rate, mid, speed, t):
    z = (mid - 0.5 * speed[:, None] * t) / STEP
    delta = sample(rate, np.arange(len(mid))[:, None], z.imag + RADIUS, z.real + RADIUS)
    return limit(0.68 * (t + 0.4) * np.exp(-t / 4.0) * delta, 3.5)
