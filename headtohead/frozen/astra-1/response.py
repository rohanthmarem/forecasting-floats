import numpy as np
from ocean import limit
from scipy import ndimage


def warm(h):
    return 0.5 - 0.5 * np.cos(np.broadcast_to(h.season, h.freq.shape) - 0.40)


def oscillator(wind, freq, damping):
    r = np.exp(-(damping + 1j * freq) / 24)
    prev = wind[:, 0]
    out = np.empty_like(wind)
    for k in range(wind.shape[1]):
        velocity = r * prev + (1 - r) * wind[:, k]
        out[:, k] = (velocity + prev) * 0.5
        prev = velocity
    return out


def average3(x):
    return x.reshape(len(x), -1, 3).mean(axis=-1)


def midpoint(x):
    return 0.5 * (x[:, :-1] + x[:, 1:])


def response_features(h, wind, wave, stokes):
    season = 2 * warm(h)[:, None] - 1
    lat = np.clip((h.lat[:, None] - 31) / 12, -1, 1.8)
    speed = abs(wind)
    stress = np.minimum((speed - 8) / 8, 1.7) * wind
    q = oscillator(wind, h.freq, 1.5)
    r = oscillator(wind, h.freq, 6.0)
    sq = oscillator(stress, h.freq, 1.5)
    surface = limit(stokes, 6.0)
    smoothed = ndimage.gaussian_filter1d(wind, 2.9, axis=1, mode="nearest")
    features = (
        wind,
        season * wind,
        stress,
        q,
        q * season,
        sq,
        r - q,
        wave,
        surface,
        lat * wind,
        lat * q,
        smoothed - wind,
        oscillator(stress, h.freq, 6.0) - sq,
        season * stress,
        season * wave,
        season * surface,
    )
    return [average3(x) for x in features]


def history_noise(h):
    e = abs(np.diff(h.xy[:, -193:], n=2))
    s = np.quantile(e, 0.85, axis=1)
    excess = np.clip(0.3 * (s - 0.65), 0, 2)
    noise = np.minimum(
        6, ndimage.uniform_filter1d(np.minimum(e, 9), 9, axis=1, mode="nearest")[:, -181::3]
    )
    delta = np.clip(0.35 * noise - 0.20, 0, None) + 0.4 * excess[:, None]
    delta[:, -1] += 0.09 * (1 + np.maximum(0, h.info[:, 4] - 1))
    return np.hypot(delta, h.measurement)


def matern(d, scale):
    t = d / scale
    return (1 + t) * np.exp(-t)


def current_variance(h):
    lat = np.clip((h.lat - 30) / 12, -0.75, 1.3)
    return np.exp(0.42 * lat)


def oscillatory_covariances(h, delta):
    d = abs(delta)
    phase = h.freq[:, None, None] * delta
    yield 76 * matern(d, 1.8) * np.exp(-1j * phase)
    yield 39 * matern(d, 0.15) * np.exp(-1.15j * phase) + 5 * matern(d, 0.11) * np.exp(0.75j * phase)
    tide = np.exp(-2j * np.pi * 1.93227 * delta)
    yield np.broadcast_to(13 * matern(d, 3.5) * (tide + 0.14 * tide.conj()), phase.shape)


def observation_noise(h):
    var = (history_noise(h) * 8) ** 2
    idx = np.arange(60)
    out = np.zeros((len(h.ref), 60, 60))
    out[:, idx, idx] = 3.5 + var[:, :-1] + var[:, 1:]
    out[:, idx[1:], idx[:-1]] = -0.5 - var[:, 1:-1]
    out[:, idx[:-1], idx[1:]] = -0.5 - var[:, 1:-1]
    return out


def history_matrix(h):
    t = np.arange(60) / 8
    delta = t[:, None] - t
    base = current_variance(h)[:, None, None]
    slow = 1.12 + 0.75 * warm(h)[:, None, None]
    ocean = base * (95 * matern(abs(delta), slow) + 33 * matern(abs(delta), 0.41))
    components = sum(oscillatory_covariances(h, delta), start=ocean)
    return components + observation_noise(h)
