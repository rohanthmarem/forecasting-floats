from types import SimpleNamespace

import numpy as np
from dynamics import covariance, eddy_kernel, packed, vector
from ocean import to_geo, to_xy
from response import current_variance, matern
from scipy.linalg import cho_factor, cho_solve

TIMES = np.arange(-59.5, 0.5) / 8
WINDOWS = TIMES.reshape(10, 6).mean(axis=1)


def nearby(h, state, path):
    moving = h.info[:, 3] > 1.0
    fixes = to_geo(h.xy[:, -1], h.ref)
    distance = abs(to_xy(fixes[:, None], fixes[None]))
    ii, jj = np.nonzero(moving[:, None] & moving[None] & (distance > 1.0) & (distance < 540.0))
    tracks = to_geo(state.x, h.ref[:, None])
    offsets = to_xy(tracks[jj], h.ref[ii, None])
    centers = offsets.reshape(len(ii), 10, 6).mean(axis=-1)
    ahead = np.min(abs(path.z[ii, ::16, None] - centers[:, None]), axis=(1, 2))
    history = np.min(abs(state.x[ii, ::6] - offsets[:, ::6]), axis=1)
    near = np.minimum(np.minimum(ahead, history), distance[ii, jj]) < 265
    order = np.argsort(ahead + 0.28 * distance[ii, jj], kind="stable")
    keep = np.zeros(len(ii), bool)
    for i in np.unique(ii):
        k = order[(ii[order] == i) & near[order]]
        keep[k[:5]] = True
    return ii[keep], jj[keep], centers[keep]


def geometry(h, state, i, j):
    width = np.sqrt(120 / (h.lat[i] + h.lat[j] + 60))
    power = current_variance(h) * state.amp[:, 0]
    shared = np.sqrt(power[i] * power[j])
    phase = 0.5 * (state.speed[i] + state.speed[j])
    return width[:, None, None], shared[:, None, None], phase[:, None, None]


def correlation(geo, x, y, dt):
    width, shared, phase = geo
    offset = x[:, :, None] - y[:, None, :] - phase * dt
    delay = abs(dt) / width
    a, b = eddy_kernel(offset, 76 * width, 45.0 * shared * matern(delay, 14.0))
    c, d = eddy_kernel(offset, 43 * width, 22.0 * shared * matern(delay, 2.45))
    return a + c, b + d


def fit(h, state, path, residual):
    first, second, centers = nearby(h, state, path)
    if not len(first):
        return None
    geo = geometry(h, state, first, second)
    cross = covariance(*correlation(geo, state.x[first], centers, TIMES[:, None] - WINDOWS))
    weights = state.scale[second].reshape(len(first), 10, 6).mean(axis=-1)
    factors = np.tile(weights, (1, 2))
    cross *= np.tile(state.scale[first], (1, 2))[:, :, None] * factors[:, None, :]
    project = state.inverse[first] @ cross
    data = packed(residual)
    own = (state.inverse @ data[:, :, None])[:, :, 0]
    reduction = np.kron(np.eye(20), np.ones((6, 1)) / 6)
    cov = reduction.T @ np.linalg.inv(state.inverse) @ reduction
    rhs = data[second] @ reduction - (own[first, None] @ cross)[:, 0]
    coeff = np.zeros_like(rhs)
    for i in np.unique(first):
        ix = np.flatnonzero(first == i)
        n = len(ix)
        matrix = np.zeros((n, n, 20, 20))
        matrix[np.arange(n), np.arange(n)] = cov[second[ix]]
        if n > 1:
            u, v = np.triu_indices(n, 1)
            a, b = ix[u], ix[v]
            relative = geometry(h, state, second[a], second[b])
            shared = covariance(
                *correlation(relative, centers[a], centers[b], WINDOWS[:, None] - WINDOWS)
            )
            shared *= factors[a, :, None] * factors[b, None, :]
            matrix[u, v] = shared
            matrix[v, u] = shared.swapaxes(1, 2)
        system = matrix.transpose(0, 2, 1, 3).reshape(n * 20, n * 20)
        left = cross[ix].transpose(1, 0, 2).reshape(120, n * 20)
        right = project[ix].transpose(1, 0, 2).reshape(120, n * 20)
        system -= left.T @ right
        for jitter in (0.02, 5.0, 40.0):
            try:
                factor = cho_factor(system + jitter * np.eye(n * 20))
                coeff[ix] = cho_solve(factor, rhs[ix].ravel()).reshape(n, 20)
                break
            except np.linalg.LinAlgError:
                continue
    change = np.zeros_like(own)
    np.add.at(change, first, -(project @ coeff[:, :, None])[:, :, 0])
    return SimpleNamespace(
        first=first,
        centers=centers,
        geo=geo,
        correction=0.5 * vector(change),
        coeff=0.5 * vector(coeff) * weights,
    )


def update(context, positions, t, bias):
    c, p = correlation(context.geo, positions[context.first], context.centers, t - WINDOWS)
    weights = context.coeff[:, None]
    values = np.sum(c * weights + p * weights.conj(), axis=-1)
    np.add.at(bias, context.first, values)
