from types import SimpleNamespace

import numpy as np
from ocean import limit
from response import (
    current_variance,
    matern,
    midpoint,
    observation_noise,
    oscillatory_covariances,
)
from sea import eddy_scale, evolving_current, local_field


def packed(z):
    return np.concatenate((z.real, z.imag), axis=-1)


def vector(x):
    u, v = np.split(x, 2, axis=-1)
    return u + 1j * v


def covariance(c, pseudo=0.0):
    a = c + pseudo
    b = c - pseudo
    return 0.5 * np.concatenate(
        [np.concatenate([a.real, -b.imag], axis=-1), np.concatenate([a.imag, b.real], axis=-1)], axis=-2
    )


def eddy_kernel(distance, length, amplitude):
    z = distance / length
    d = abs(z) ** 2 * 0.5
    weight = amplitude * np.exp(-d)
    return (1 - d) * weight, 0.5 * z * z * weight


def spatial_covariance(h, distance, delay, speed):
    width = np.sqrt(60 / (h.lat[:, None, None] + 30))
    variance = current_variance(h)[:, None, None]
    relative = distance - delay * speed[:, None, None]
    dt = abs(delay)
    large, rotation = eddy_kernel(relative, 76 * width, 50.0 * variance * matern(dt, 14.0 * width))
    middle, spin = eddy_kernel(relative, 43 * width, 34.0 * variance * matern(dt, 2.45 * width))
    small, turn = eddy_kernel(relative, 20 * width, 33 * variance * matern(dt, 0.75))
    return (large + middle + 3.0 * variance * matern(dt, 1.5), rotation + spin), (small, turn)


def kernel_parts(h, x, speed, scale):
    t = np.arange(-60, 0) / 8
    delay = t[:, None] - t
    offsets = x[:, :, None] - x[:, None, :]
    parts = [covariance(c, p) for c, p in spatial_covariance(h, offsets, delay, speed)]
    factors = np.tile(scale, (1, 2))
    for component in parts:
        component *= factors[:, :, None] * factors[:, None, :]
    parts.extend(covariance(k) for k in oscillatory_covariances(h, delay))
    parts.append(covariance(observation_noise(h)))
    return np.stack(parts, axis=1)


def fit_scales(parts, residual, iterations, inflation=1.0):
    y = packed(residual)
    regularization = np.diag(np.array([0.9, 0.7, 1.1, 0.7, 1.2, 1.0]) ** -2)
    logs = np.zeros(parts.shape[:2])
    for j in range(iterations + 1):
        amplitudes = np.exp(logs)
        if j == iterations:
            amplitudes[:, -1] *= inflation
        matrix = np.einsum("nk,nkij->nij", amplitudes, parts)
        inverse = np.linalg.inv(matrix)
        alpha = inverse @ y[..., None]
        if j == iterations:
            break
        projection = (inverse[:, None] @ parts) * amplitudes[:, :, None, None]
        explained = np.einsum("ndi,nkdi->nk", alpha, projection.swapaxes(-1, -2) @ y[:, None, :, None])
        degrees = projection.trace(axis1=2, axis2=3)
        gradient = 0.5 * (explained - degrees) - logs @ regularization
        information = 0.5 * np.einsum("naij,nbji->nab", projection, projection) + regularization
        step = np.linalg.solve(information, gradient[..., None])[..., 0]
        logs += np.clip(step, -1.0, 1.0) * (0.78 if j < 2 else 0.55)
    return amplitudes, inverse, 0.5 * vector(alpha[..., 0])


def high_frequency(h, amplitudes, alpha):
    delay = np.arange(80)[:, None] / 8 - np.arange(-60, 0) / 8
    velocity = np.zeros((*alpha.shape[:2], 80), complex)
    for i, kernel in enumerate(oscillatory_covariances(h, delay), 2):
        effect = (kernel @ alpha.swapaxes(1, 2)).swapaxes(1, 2)
        velocity += effect * amplitudes[:, i, None, None]
    return velocity


def background(h, sea, phase):
    x = midpoint(h.xy[:, -181::3])
    speed = 0.3 * phase - 1.05
    current = 0.8 * local_field(h, sea, 4, x)
    observed = np.diff(h.xy[:, -181::3]) * 8
    past = x - phase[:, None] * ((np.arange(-59.5, 0.5) / 8) + 1)
    raw = local_field(h, sea, "scale", past)
    center = np.exp(np.mean(np.log(raw), axis=1, keepdims=True))
    scale = np.clip(raw / center, 0.58, 1.73)
    parts = kernel_parts(h, x, speed, scale)
    return SimpleNamespace(
        x=x, phase=phase, speed=speed, current=current, observed=observed, scale=scale, center=center
    ), parts


def fit(h, base, parts, wind, iterations=3):
    observed, current = base.observed, base.current
    residual = observed - current - wind[:, :60]
    inflation = 1.0 + 1.8 * np.any(h.measurement, axis=1)
    amplitudes, inverse, alpha = fit_scales(parts, residual, iterations, inflation)
    rapid = high_frequency(h, amplitudes, alpha[:, None, :])[:, 0]
    return SimpleNamespace(
        **vars(base),
        residual=residual,
        amp=amplitudes,
        inverse=inverse,
        alpha=alpha * base.scale,
        rapid=rapid,
    )


def correction(h, state, z, k):
    delay = (k - np.arange(-60, 0)) / 8
    delta = z[:, :, None] - state.x[:, None, :]
    big, small = spatial_covariance(h, delta, delay, state.speed)
    a, b = state.amp[:, 0, None, None], state.amp[:, 1, None, None]
    c = a * big[0] + b * small[0]
    j = a * big[1] + b * small[1]
    alpha = state.alpha[:, None, :] if state.alpha.ndim == 2 else state.alpha
    return np.sum(c * alpha + j * alpha.conj(), axis=-1)


def integrate(h, sea, wind, state):
    z = h.xy[:, -1].copy()
    paths = [z]
    currents = []
    v = state.current[:, -1] + state.residual[:, -4:].mean(axis=1)
    forcing = wind[:, 60:] + state.rapid
    for k in range(80):
        t = (k + 0.5) / 8
        mid = z + (v + forcing[:, k]) * 0.0625
        width = round(4 + 2 * t / 10)
        location = mid - state.phase * (t + 1)
        prior = evolving_current(h, sea, mid, location, width, t)
        g = limit(prior, 118) * 0.8 * (0.9 + 0.1 * np.exp(-t / 5))
        bias = correction(h, state, mid[:, None], k)[:, 0]
        bias *= eddy_scale(h, sea, state.center[:, 0], location)
        v = g + 0.9 * bias
        z = z + (v + forcing[:, k]) * 0.125
        paths.append(z)
        currents.append(g)
    return SimpleNamespace(z=np.stack(paths, axis=1), g=np.stack(currents, axis=1))
