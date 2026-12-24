import numpy as np
from scipy.linalg import cho_solve
from scipy.ndimage import map_coordinates

from drift import KM_PER_DEGREE, groups, lower_root, offsets, response_basis, stacked
from inputs import Field
from ocean import FORECAST_STEPS, GRAVITY, HALF_DAY


def residual_weights(obs, energy, covariance, response):
    basis = np.column_stack([stacked(v) for v in response_basis(obs["flow"], obs["wind"], obs["slab"])])
    gap = stacked(obs["speed"]) - basis @ response[0]
    weights = np.zeros_like(gap)
    for members in groups(obs, limit=150.0, largest=30):
        pick = np.isin(obs["buoy"], members)
        both = np.r_[pick, pick]
        matrix = covariance.matrix(obs["lat"][pick], obs["lon"][pick], obs["day"][pick], energy[pick], obs["buoy"][pick])
        weights[both] = cho_solve((lower_root(matrix), True), gap[both], check_finite=False)
    return weights[:len(energy)], weights[len(energy):]


def observed_height(model, obs, energy, currents, covariance, response, reach=170.0):
    east_weight, north_weight = residual_weights(obs, energy, covariance, response)
    share, length, memory = covariance.scales[1]
    size = covariance.amplitude(energy) * share * np.exp(obs["day"] / memory)
    stream = np.zeros((len(model.lat), len(model.lon)))
    dlat, dlon = model.lat[1] - model.lat[0], model.lon[1] - model.lon[0]
    for k in range(len(energy)):
        row = int(round((obs["lat"][k] - model.lat[0]) / dlat))
        column = int(round((obs["lon"][k] - model.lon[0]) / dlon))
        tall = int(reach / (dlat * KM_PER_DEGREE)) + 1
        wide = int(reach / (dlon * KM_PER_DEGREE * np.cos(np.deg2rad(obs["lat"][k])))) + 1
        rows = slice(max(row - tall, 0), max(row + tall + 1, 0))
        columns = slice(max(column - wide, 0), max(column + wide + 1, 0))
        dx, dy = offsets(model.lat[rows][:, None], model.lon[columns][None], obs["lat"][k], obs["lon"][k])
        dx = dx - covariance.drift * obs["day"][k]
        bump = size[k] * np.exp(-(dx * dx + dy * dy) / (2 * length * length))
        stream[rows, columns] += bump * (dx * north_weight[k] - dy * east_weight[k])
    lat, lon = np.meshgrid(model.lat, model.lon, indexing="ij")
    stream *= covariance.amplitude(currents.energy(lat.ravel(), lon.ravel())).reshape(stream.shape)
    return stream * 1000.0 * model.coriolis[:, None] / GRAVITY


def evolved_correction(currents, obs, energy, covariance, response, cutoff, memory):
    model = currents.model
    extra = observed_height(model, obs, energy, currents, covariance, response)
    nudged = model.evolve(currents.present + extra, FORECAST_STEPS)
    still, fade = model.velocity(extra), covariance.scales[1][2]
    columns, rows = np.meshgrid(np.arange(len(model.lon)), np.arange(len(model.lat)))
    changes = [np.zeros_like(still)]
    for k in range(FORECAST_STEPS):
        day = (k + 1) / 2
        source = columns + (covariance.drift * day * 1000 / model.dx)[:, None]
        carried = np.stack([map_coordinates(part, [rows, source], order=1, mode="nearest") for part in still])
        moving = model.velocity(nudged[k]) - model.velocity(currents.future[k])
        changes.append(np.exp(-day / memory) * moving - np.exp(-day / fade) * carried)
    times = [cutoff + HALF_DAY * k for k in range(FORECAST_STEPS + 1)]
    return Field(times, np.stack(changes).astype(np.float32), *currents.box)
