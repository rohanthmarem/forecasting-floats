from types import SimpleNamespace

import numpy as np
from ocean import limit, sample, to_geo, weather
from response import (
    average3,
    history_matrix,
    midpoint,
    oscillator,
    response_features,
    warm,
)
from scipy import ndimage
from scipy.special import expit
from sea import local_field


def past_fields(h, f, sea):
    loc = to_geo(h.xy[:, -186:], h.ref[:, None])
    wind = weather(f.wind, f.gtime, loc, np.arange(-185, 1))
    wavetime = np.arange(-155, 1)
    wave = weather(f.wave, f.wtime, loc[:, -156:], wavetime)
    stokes = weather(f.stokes, f.wtime, loc[:, -156:], wavetime)
    height = weather(f.height, f.wtime, loc[:, -156:], wavetime)
    xy = h.xy[:, -181::3]
    geo = [local_field(h, sea, k, xy) for k in [2, 5, 8]]
    return SimpleNamespace(
        wind=wind, wave=wave, stokes=stokes, height=height, ssh2=geo[0], ssh5=geo[1], ssh8=geo[2]
    )


def future_fields(h, f, paths=None):
    t = np.arange(240) + 0.5
    if paths is None:
        loc = h.ref[:, None]
    else:
        xy = sample(paths, np.arange(len(paths))[:, None], t / 3)
        loc = to_geo(xy, h.ref[:, None])
    wind = weather(f.wind, f.gtime, loc, t)
    ens = weather(f.ens, f.etime, loc, t)
    wave = weather(f.wave, f.wtime, loc, t)
    stokes = weather(f.stokes, f.wtime, loc, t)
    return SimpleNamespace(gfs=wind, gefs=ens, wave=wave, stokes=stokes)


def combine_fields(initial, updated):
    return SimpleNamespace(
        **{key: 0.2 * value + 0.8 * getattr(updated, key) for key, value in vars(initial).items()}
    )


def wind_basis(h, past, future):
    t = np.arange(240) + 0.5
    blend = [0.12, 0.19, 0.33, 0.55, 0.72, 0.84]
    share = np.interp(t, np.arange(0, 241, 48), blend)
    fw = future.gfs + (future.gefs - future.gfs) * share
    wind = np.column_stack([midpoint(past.wind[:, -181:]), fw])
    wave = np.column_stack([np.pad(midpoint(past.wave), ((0, 0), (25, 0)), mode="edge"), future.wave])
    stokes = np.column_stack(
        [np.pad(midpoint(past.stokes), ((0, 0), (25, 0)), mode="edge"), future.stokes]
    )
    basis = response_features(h, wind, wave, stokes)
    smooth = ndimage.gaussian_filter1d(abs(wind), 18, axis=1, mode="nearest")
    adv = 0.15 * (smooth - 8) * wind
    basis.extend(
        [
            average3(adv),
            average3(oscillator(adv, h.freq, 1.5)),
            average3(oscillator(wind, h.freq, 1.0) - oscillator(wind, h.freq, 1.8)),
        ]
    )
    return np.stack(basis, axis=-1)


def spectrum(v):
    n = len(v)
    x = v.reshape(n, -1, 96)
    fft = np.fft.fft((x - x.mean(axis=-1, keepdims=True)) * np.hanning(96), axis=-1)
    freq = np.fft.fftfreq(96, 1 / 24)
    power = abs(fft) ** 2 / (96 * 0.375)
    result = []
    for left, right in [
        (0.1, 0.49),
        (0.49, 0.96),
        (0.96, 1.65),
        (1.65, 2.3),
        (2.3, 3.5),
        (3.5, 6),
        (6, 12.25),
    ]:
        for sign in [-1, 1]:
            selected = (sign * freq >= left) & (sign * freq < right)
            value = np.sqrt(power[:, :, selected].mean(axis=-1))
            result.append(np.median(value, axis=1))
    return result


def type_features(h, past):
    m = h.info
    vel = limit(np.diff(h.xy, axis=1) * 24, 80.0)
    v = vel[:, :288]
    initial = [
        np.ones(len(m)),
        m[:, 1],
        m[:, 1] == 1,
        np.tanh(m[:, 2] * 95),
        m[:, 7],
        m[:, 7] > 0.94,
        m[:, 8],
        m[:, 8] > 0.995,
        np.clip((m[:, 0] - 465) / 16, -3, 1),
        m[:, 2] == 0,
        np.tanh(m[:, 12] - 0.6),
        np.tanh(0.85 * (m[:, 12] - 1.8)),
        h.lat,
        warm(h),
        h.lon,
    ]
    features = [m[:, k] for k in [10, 12, 14, 16, 18, 20]]
    features.extend(spectrum(v))

    def median(x):
        return np.median(abs(x), axis=1)

    xy = h.xy[:, :289]
    features.extend([median(v), median(np.diff(xy[:, ::24])), median(np.diff(xy[:, ::24], n=2))])
    for k in [1, 3, 6, 12, 24, 48]:
        vv = np.diff(xy[:, ::k])
        features.extend([np.quantile(abs(vv), 0.75, axis=1), median(np.diff(vv))])
    features.extend([median(np.diff(v, n=k)) for k in [2, 3]])
    features.extend(spectrum(vel[:, -192:]))
    wind = past.wind[:, -180:]
    last = vel[:, -180:]
    features.extend(
        [
            abs(wind).mean(1),
            wind.std(1),
            past.height[:, -144:].mean(1),
            np.std(np.diff(wind[:, ::6]), axis=1),
            median(last),
            last.std(1),
            median(np.diff(h.xy[:, -181::24], n=2)),
            abs(past.ssh5[:, -60:]).mean(1),
        ]
    )
    return np.column_stack(
        [np.column_stack(initial), np.log(np.maximum(np.column_stack(features), 0.01))]
    )


def wind_probability(h, past, basis, weights):
    features = type_features(h, past)
    X = np.clip((features - weights["center"]) / weights["std"], -2.7, 2.7)
    log_odds = X @ weights["prior"]
    g = midpoint(past.ssh5)
    extra = np.stack(
        [g, midpoint(past.ssh2) - g, midpoint(past.ssh8) - g, np.diff(h.xy[:, -181::3]) * 8], axis=2
    )
    design = np.concatenate([basis[:, :60, :-3], extra], axis=2)
    residuals = design @ weights["profile"].T
    alpha = np.linalg.solve(history_matrix(h), residuals)
    loss = np.sum((residuals.conj() * alpha).real, axis=1)
    evidence = 80 * np.log((20 + loss[:, 0]) / (20 + loss[:, 1]))
    return expit(log_odds + np.clip(evidence / 2.3, -10.0, 10.0))


def wind_forcing(basis, pr, weights):
    wind = basis @ weights["wind"].T
    wind[:, 60:] *= 1.045 + 0.05j
    effect = wind[:, :, 0] + pr[:, None] * (wind[:, :, 1] - wind[:, :, 0])
    return effect, wind
