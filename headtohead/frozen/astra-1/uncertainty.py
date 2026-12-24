import numpy as np
from ocean import LEADS, sea_indices, to_geo, to_xy
from scipy import ndimage
from sea import local_field


def spread_inputs(h, state, path, cases, probability, large_current, deviations):
    def running(x):
        return np.cumsum(x, axis=1)[:, 15::16] / (LEADS * 8)

    reach = abs(path.z[:, 16::16] - h.xy[:, -1:]) / LEADS
    current_change = np.sqrt(np.maximum(0.0, running(abs(path.g) ** 2) - abs(running(path.g)) ** 2))
    case_gap = abs(running(cases[:, 60:, 1] - cases[:, 60:, 0]))
    sensitivity = (0.08 + probability * (1 - probability))[:, None] * case_gap
    scales = np.sqrt((abs(deviations) ** 2).mean(axis=2))
    features = [
        h.lon[:, None],
        h.info[:, 1:2],
        np.log(2 + np.diff(h.xy[:, ::24]).std(1, keepdims=True)),
        np.log(3 + abs(large_current[:, None])),
        np.log(state.amp[:, :1]),
        np.log(3 + current_change),
        np.log(3 + reach),
        np.log(1 + sensitivity),
        np.log(np.maximum(0.01, scales / LEADS)),
    ]
    return np.stack(np.broadcast_arrays(*features), axis=-1)


def unit_members():
    i = np.arange(50)
    radius = np.sqrt(7 * ((1 - (i + 0.5) / 50) ** (-2 / 7) - 1))
    z = radius * np.exp(1j * np.pi * (np.sqrt(5) - 1) * i)
    return z - z.mean()


def constrain_members(h, sea, draws):
    lat, lon = sea_indices(sea, to_geo(draws, h.ref[:, None, None]))
    i, j = np.rint(lat).astype(int), np.rint(lon).astype(int)
    inside = (i >= 0) & (i < len(sea.slat)) & (j >= 0) & (j < len(sea.slon))
    i = np.clip(i, 0, len(sea.slat) - 1)
    j = np.clip(j, 0, len(sea.slon) - 1)
    dry = inside & ~sea.wet[i, j] & (h.info[:, 3, None, None] > 1.0)
    if dry.any():
        rows, cols = ndimage.distance_transform_edt(
            ~sea.wet, return_distances=False, return_indices=True
        )
        shore = sea.slon[cols[i[dry], j[dry]]] + 1j * sea.slat[rows[i[dry], j[dry]]]
        draws[dry] = to_xy(shore, h.ref[np.nonzero(dry)[0]])


def ensemble(h, sea, state, path, cases, probability, point, sample, weights):
    d = sample - sample.mean(axis=2, keepdims=True)
    large = local_field(h, sea, 13, h.xy[:, -1])
    inputs = spread_inputs(h, state, path, cases, probability, large, d)
    features = np.clip((inputs - weights["sc_center"]) / weights["sc_std"], -3.0, 3.0)
    parameters = weights["sc_coef"]
    sigma = np.exp(features @ parameters[5:] + parameters[:5])
    ecc = (d**2).mean(axis=2) / np.maximum(1.0e-5, (abs(d) ** 2).mean(axis=2))
    stretch = 0.8 * ecc / (1 + np.sqrt(np.maximum(1 - abs(ecc) ** 2, 0)))
    z = unit_members()
    scatter = (z + stretch[:, :, None] * z.conj()) / np.sqrt(1 + abs(stretch[:, :, None]) ** 2)
    sigma *= 0.98 * np.exp(0.36 * (abs(stretch) - 0.15))
    return point[:, :, None] + sigma[:, :, None] * scatter
