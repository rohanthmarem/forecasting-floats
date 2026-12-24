from types import SimpleNamespace

import numpy as np
from ocean import limit
from sea import local_field


def ramp(x, lower, upper):
    return np.clip((x - lower) / (upper - lower), 0.0, 1.0)


def jet_probability(h, sea, state, current):
    day = abs(current[:, -8:].mean(1))
    two_days = abs(current[:, -16:].mean(1))
    three_days = abs(current.mean(1))
    speed = 0.55 * three_days + 0.25 * two_days + 0.20 * day
    now = abs(local_field(h, sea, 4, h.xy[:, -1]))
    past = abs(state.current[:, -24:]).mean(1) / 0.8
    strength = 0.6 * now + 0.4 * past
    return ramp(speed, 50, 98) * ramp(day, 35, 68) * ramp(strength, 22, 47)


def streamline_forecast(q, sea, width, ratio, windage, rng):
    shape = len(q.ref), 256

    def normal():
        return rng.standard_normal(shape)

    offset = 16 * (normal() + 1j * normal())
    phase = 0.5 * q.phase[:, None] + normal() + 1j * normal()
    t = np.arange(-23.5, 0.5) / 8
    x = q.history[:, None, :] + offset[:, :, None] - phase[:, :, None] * (t + 1)
    prior = local_field(q, sea, width, x)
    weight = np.exp(t)
    weight /= weight.sum()
    obs = q.current[:, None, :]
    strength = ((obs * prior.conj()).real * weight).sum(-1) + ratio * 55**2
    power = (abs(prior) ** 2 * weight).sum(-1) + 55**2
    factor = np.clip(strength / power, 0.72 * ratio, 1.35 * ratio)
    error = (abs(obs - factor[:, :, None] * prior) ** 2 * weight).sum(-1)
    scale = 15 + 0.25 * abs(q.current[:, -8:].mean(1, keepdims=True))
    probability = np.exp(-0.55 * (error - error.min(1, keepdims=True)) / scale**2)
    probability /= probability.sum(1, keepdims=True)
    initial = factor + 0.13 * ratio * normal()
    late = ratio * (1 + 0.21 * normal())
    exposure = windage + 0.35 * normal()
    z = q.start[:, None] + offset - phase
    noise = 2 * (normal() + 1j * normal())
    locations = []
    for k in range(160):
        if k % 8 == 0:
            noise = 0.74 * noise + 2.2 * (normal() + 1j * normal())
        gain = late + (initial - late) * np.exp(-k / (16 * 7))
        shift = exposure * q.wind[:, k // 2, None] + noise - 0.6 * phase
        first = limit(gain * local_field(q, sea, width, z), 200.0) + shift
        middle = limit(gain * local_field(q, sea, width, z + first / 32), 200.0) + shift
        z += middle / 16
        if (k + 1) % 32 == 0:
            end = z - offset + (1 + (k + 1) / 16) * phase
            locations.append((end * probability).sum(1))
    return np.stack(locations, axis=1)


def mixture_median(base, jet, uncertainty, fraction):
    scatter = np.concatenate((uncertainty, -uncertainty), axis=2)
    positions = np.concatenate((base[:, :, None] + scatter, jet[:, :, None] + scatter), axis=2)
    f = np.broadcast_to(fraction[:, None, None], scatter.shape)
    mass = np.concatenate((1 - f, f), axis=2)[:, :, None, :]
    limit_km = 3 * np.array([30.0, 55.0, 75.0, 90.0, 105.0])[None, :, None, None]
    choices = np.stack([base, jet, base + fraction[:, None] * (jet - base)], axis=2)
    for _ in range(20):
        distance = abs(positions[:, :, None, :] - choices[:, :, :, None])
        weights = mass * (distance < limit_km) / np.maximum(distance, 0.1)
        total = weights.sum(3)
        update = (weights * positions[:, :, None, :]).sum(3)
        choices = np.divide(update, total, out=choices, where=total > 0)
    distance = abs(positions[:, :, None, :] - choices[:, :, :, None])
    risk = np.sum(mass * np.minimum(distance, limit_km), axis=3)
    estimate = np.take_along_axis(choices, risk.argmin(2)[:, :, None], axis=2)[:, :, 0]
    estimate[fraction == 0] = base[fraction == 0]
    estimate[fraction == 1] = jet[fraction == 1]
    return estimate


def follow_jets(h, sea, state, wind, point, members):
    current = state.observed[:, -24:] - wind[:, 36:60]
    probability = jet_probability(h, sea, state, current)
    rows = probability > 0.01
    if not rows.any():
        return
    q = SimpleNamespace(
        ref=h.ref[rows],
        phase=state.phase[rows],
        start=h.xy[rows, -1],
        history=state.x[rows, -24:],
        current=current[rows],
        wind=wind[rows, 60:],
    )
    rng = np.random.default_rng(237521)
    narrow = streamline_forecast(q, sea, 2, 1.35, 0.45, rng)
    broad = streamline_forecast(q, sea, 4, 1.7, 0.70, rng)
    estimate = (2 * narrow + broad) / 3
    speed = abs(estimate[:, :2] - q.start[:, None]) / np.array([2.0, 4.0])
    persistence = ramp(0.3 * speed[:, 0] + 0.7 * speed[:, 1], 45.0, 90.0)
    share = 0.9 * probability[rows] * persistence
    change = estimate - point[rows]
    point[rows] = mixture_median(point[rows], estimate, members[rows] - point[rows, :, None], share)
    rank = ((11 * np.arange(50) + 7) % 50 + 0.5) / 50
    members[rows] += (rank < share[:, None, None]) * change[:, :, None]
