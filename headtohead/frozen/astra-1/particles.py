from types import SimpleNamespace
from typing import NamedTuple

import dynamics
import numpy as np
import regional
from interaction import adjustment, current_interaction
from ocean import limit
from response import (
    current_variance,
    matern,
    observation_noise,
    oscillatory_covariances,
)
from sea import eddy_scale, evolving_current


class Simulation(NamedTuple):
    strength: float
    increase: float
    width_end: int = 5
    retention: float = 0.97
    bias_factor: float = 0.95
    error_scale: float = 1.0
    phase_noise: float = 0.0
    reliability: float = 0.60


DIRECT = Simulation(0.79, 0.0, width_end=6, retention=0.89)
VARIANTS = (
    Simulation(0.815, 0.055),
    Simulation(0.860, 0.045, width_end=4, bias_factor=1.0, error_scale=0.89, phase_noise=1.7),
    Simulation(0.835, 0.055, phase_noise=1.6, reliability=0.45),
)


def paired(x):
    return np.concatenate([x, -x], axis=1)


def posterior(h, state, basis, wind):
    factors = np.stack([0.275 * basis[:, :, 0], 0.30 * basis[:, :, 3]], axis=-1)
    design = np.concatenate([factors[:, :60].real, factors[:, :60].imag], axis=1)
    projection = design.swapaxes(1, 2) @ state.inverse
    precision = projection @ design + np.eye(2)
    cov = np.linalg.inv(precision)
    shift = cov @ projection @ dynamics.packed(state.residual)[..., None]
    adjusted = wind + (factors @ shift)[..., 0]
    season = h.season - 0.56
    adjusted[:, 60:] *= 1.0 - (0.054 + 0.060j) * np.cos(season)
    inertial = np.clip(np.log(state.amp[:, 2]) + 0.26, -1.1, 1.3)
    response = 0.5 * (basis[:, 60:, 0] + basis[:, 60:, 3])
    adjusted[:, 60:] += 0.12 * inertial[:, None] * response
    adjusted *= 1.0 + (0.010 - 0.023j) * np.sin(season)
    return adjusted, factors, np.linalg.cholesky(cov)


def temporal_draws(h, state, size, rng):
    t = np.arange(140) / 8
    dt = t[:, None] - t
    power = 3.0 * current_variance(h) * state.amp[:, 0]
    matrix = (power[:, None, None] * matern(abs(dt), 1.5)).astype(complex)
    for i, component in enumerate(oscillatory_covariances(h, dt), 2):
        matrix += component * state.amp[:, i, None, None]
    obs = observation_noise(h)
    matrix[:, :60, :60] += obs * state.amp[:, 5, None, None]
    real, imag = rng.standard_normal((2, len(h.ref), 140, size))
    samples = np.linalg.cholesky(matrix) @ ((real + 1j * imag) / np.sqrt(2))
    return samples.swapaxes(1, 2)


def spatial_draws(h, state, size, rng):
    n = len(h.ref)
    shape = (n, size, 30)
    width = np.sqrt(60 / (h.lat + 30))
    power = current_variance(h)

    def scales(large, middle, small):
        return np.repeat(
            np.stack(np.broadcast_arrays(large, middle, small), axis=-1), [12, 10, 8], axis=-1
        )[:, None]

    length = scales(76 * width, 43 * width, 20 * width)
    times = scales(14.0 * width, 2.45 * width, 0.75)
    big = power * state.amp[:, 0]
    rms = np.sqrt(scales(50.0 * big / 12, 34.0 * big / 10, 33 * power * state.amp[:, 1] / 8))
    freq = rng.standard_t(3, size=shape) / (np.sqrt(3) * times)
    east, north = rng.standard_normal((2,) + shape)
    amplitude = (north - 1j * east) * rms
    offset = rng.random(shape) * (2 * np.pi)
    kx, ky = east / length, north / length
    rate = freq - kx * state.speed.real[:, None, None] - ky * state.speed.imag[:, None, None]

    def evaluate(x, t):
        arg = kx * x.real[..., None] + ky * x.imag[..., None] + rate * t + offset
        return np.sum(np.cos(arg) * amplitude, axis=-1)

    return evaluate


def wind_samples(h, wind_model, probability, cases, past, size, rng):
    center, factors, triangle = wind_model
    n = len(h.ref)
    shifts = (triangle @ rng.standard_normal((n, 2, size))).swapaxes(1, 2)
    delta = paired(shifts) @ factors.swapaxes(1, 2)
    rank = (rng.uniform(size=(n, 1)) + np.arange(2 * size)) / (2 * size)
    order = rng.random((n, 2 * size)).argsort(axis=1)
    high = (np.take_along_axis(rank, order, 1) < probability[:, None]).astype(float)
    difference = (cases[:, :, 1] - cases[:, :, 0])[:, None, :]
    delta += 0.75 * difference * (high - probability[:, None])[:, :, None]
    real, imag = rng.standard_normal((2, n, size, 80))
    errors = (real + 1j * imag) / np.sqrt(2)
    rho = np.exp(-1 / (8 * 1.15))
    for k in range(1, 80):
        errors[:, :, k] = errors[:, :, k - 1] * rho + errors[:, :, k] * np.sqrt(1 - rho * rho)
    times = (np.arange(80) + 0.5) / 8
    std = np.interp(times, [0, 1, 2, 4, 6, 8, 10], [1.25, 1.6, 2.15, 3.0, 4.0, 4.9, 5.5])
    weather = 0.6 + 0.4 * abs(past.wind).mean(1) / 7.5
    response = 0.71 + 0.725 * (high[:, :size] + high[:, size:])
    delta[:, :, 60:] += paired(errors * std * (response * weather[:, None])[:, :, None])
    return center[:, None, :] + delta


def simulate(h, sea, state, wind_model, probability, cases, past, rng, context, rate, settings, size=0):
    n = len(h.ref)
    phase = state.phase[:, None]
    flow = np.log(state.amp[:, 0])
    anomaly = np.clip(0.04 - 0.21 * flow, -0.42, 0.19)
    observed = state.observed - state.current * (1 + settings.reliability * anomaly[:, None])
    rotation = -0.042 - 0.022 * np.clip(flow + 0.22, -1.0, 1.3)
    motion = abs(np.diff(h.xy[:, ::24])).mean(axis=1)
    south = 0.22 + 0.34 * np.clip(np.log((1 + motion) / 18), -0.5, 1.0)
    if size:
        wind = wind_samples(h, wind_model, probability, cases, past, size, rng)
        field = spatial_draws(h, state, size, rng)
        temporal = temporal_draws(h, state, size, rng)
        samples = np.stack([field(state.x[:, k, None], (k - 59.5) / 8) for k in range(60)], axis=2)
        observed_noise = settings.error_scale * paired(
            temporal[:, :, :60] + samples * state.scale[:, None, :]
        )
        temporal_noise = settings.error_scale * paired(temporal[:, :, 60:])
        east, north = rng.standard_normal((2, n, size))
        phase = phase + settings.phase_noise * paired(east + 1j * north)
    else:
        wind = wind_model[0][:, None, :]
        temporal_noise = observed_noise = 0.0
    err = observed[:, None, :] - wind[:, :, :60] - observed_noise
    alpha = 0.5 * dynamics.vector(dynamics.packed(err) @ state.inverse)
    if context is not None:
        alpha += context.correction[:, None, :]
    smooth = SimpleNamespace(
        x=state.x, speed=state.speed, alpha=alpha * state.scale[:, None, :], amp=state.amp
    )
    forcing = wind[:, :, 60:] + dynamics.high_frequency(h, state.amp, alpha) + temporal_noise
    z = np.broadcast_to(h.xy[:, -1, None], alpha.shape[:2]).copy()
    velocity = (state.current[:, -1] + state.residual[:, -4:].mean(1))[:, None]
    paths = []
    for k in range(0, 80, 2):
        t = (k + 1) / 8
        air = forcing[:, :, k : k + 2].mean(axis=2)
        mid = z + (velocity + air) * 0.125
        width = round(4 + (settings.width_end - 4) * t / 10)
        location = mid - phase * (t + 1)
        prior = evolving_current(h, sea, mid, location, width, t)
        strength = settings.strength + settings.increase * (1 - np.exp(-t / 3))
        factor = strength * (settings.retention + (1 - settings.retention) * np.exp(-t / 5))
        adapt = 1 + (settings.reliability + 0.32 * (1 - np.exp(-t / 1.5))) * anomaly
        background = (
            limit(prior, 118.0) * factor * ((1 + 1j * rotation) * adapt)[:, None] - 1j * south[:, None]
        )
        bias = dynamics.correction(h, smooth, mid, k + 0.5)
        if context is not None:
            regional.update(context, mid, t, bias)
        fluctuation = 0.0
        if size:
            fluctuation = settings.error_scale * np.concatenate(
                [field(mid[:, :size], t), -field(mid[:, size:], t)], axis=1
            )
        scale = eddy_scale(h, sea, state.center, location)
        velocity = background + scale * (settings.bias_factor * bias + fluctuation)
        velocity += settings.bias_factor * adjustment(rate, mid, state.speed, t)
        z = z + (velocity + air) * 0.25
        if (k + 2) % 16 == 0:
            paths.append(z)
    return np.stack(paths, axis=1)


def distribution(h, sea, state, basis, wind, probability, cases, past, path):
    rng = np.random.default_rng(826019)
    model = posterior(h, state, basis, wind)
    adapt = 1 + 0.6 * np.clip(0.04 - 0.21 * np.log(state.amp[:, 0]), -0.42, 0.19)
    residual = state.observed - state.current * adapt[:, None] - model[0][:, :60]
    context = regional.fit(h, state, path, residual)
    rate = current_interaction(h, sea, state, residual, context)
    args = h, sea, state, model, probability, cases, past, rng, context, rate
    direct = simulate(*args, DIRECT)[:, :, 0]
    sample = np.concatenate([simulate(*args, cfg, size=96) for cfg in VARIANTS], axis=2)
    point = 0.54 * direct + 0.46 * np.mean(sample, axis=2)
    return point, sample, model[0]
