import csv
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for variable in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[variable] = "1"

import dynamics
import numpy as np
from jets import follow_jets
from ocean import LEADS, limit, load_forcing, load_history, to_geo
from particles import distribution
from sea import current_maps, phase_velocity
from uncertainty import constrain_members, ensemble, unit_members
from weather import (
    combine_fields,
    future_fields,
    past_fields,
    wind_basis,
    wind_forcing,
    wind_probability,
)


def estimate(h, f, sea, weights):
    phase = phase_velocity(h, sea)
    past = past_fields(h, f, sea)
    fixed = future_fields(h, f)
    basis = wind_basis(h, past, fixed)
    probability = wind_probability(h, past, basis, weights)
    wind, _ = wind_forcing(basis, probability, weights)
    base, parts = dynamics.background(h, sea, phase)
    initial = dynamics.fit(h, base, parts, wind, iterations=0)
    track = dynamics.integrate(h, sea, wind, initial)
    future = combine_fields(fixed, future_fields(h, f, track.z))
    basis = wind_basis(h, past, future)
    wind, cases = wind_forcing(basis, probability, weights)
    state = dynamics.fit(h, base, parts, wind)
    path = dynamics.integrate(h, sea, wind, state)
    return past, basis, probability, wind, cases, state, path


def model_forecast(h, f, sea, weights):
    past, basis, probability, wind, cases, state, path = estimate(h, f, sea, weights)
    point, samples, adjusted_wind = distribution(
        h, sea, state, basis, wind, probability, cases, past, path
    )
    draws = ensemble(h, sea, state, path, cases, probability, point, samples, weights)
    follow_jets(h, sea, state, adjusted_wind, point, draws)
    if not np.isfinite(point).all() or not np.isfinite(draws).all():
        raise FloatingPointError("Nonfinite trajectory")
    return point, draws


def subset(h, rows):
    return SimpleNamespace(
        **{
            key: value[rows] if isinstance(value, np.ndarray) else value
            for key, value in vars(h).items()
        }
    )


def solve(h, f, sea, weights):
    try:
        with np.errstate(all="ignore"):
            return model_forecast(h, f, sea, weights)
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        print(f"Retrying {len(h.ref)} tracks after {error}", file=sys.stderr)
        if len(h.ref) == 1:
            velocity = limit((h.xy[:, -1:] - h.xy[:, -49:-48]) * 0.5, 65.0)
            point = h.xy[:, -1:] + 4 * (1 - np.exp(-LEADS / 4)) * velocity
            return point, point[:, :, None] + (9 * LEADS[:, None]) * unit_members()
        middle = len(h.ref) // 2
        left = solve(subset(h, slice(None, middle)), f, sea, weights)
        right = solve(subset(h, slice(middle, None)), f, sea, weights)
        return np.concatenate((left[0], right[0])), np.concatenate((left[1], right[1]))


def forecast(h, f, weights):
    sea = current_maps(f, weights)
    point, draws = solve(h, f, sea, weights)
    still = h.info[:, 3] <= 1.0
    point[still] = 0.0
    if np.any(still):
        radius = np.clip(np.quantile(abs(h.xy[still, -72:]), 0.7, axis=1), 0.01, 0.5)
        draws[still] = radius[:, None, None] * unit_members()
    constrain_members(h, sea, draws)
    return point, draws


def unlocated_prior(simulations, forcing):
    if len(simulations):
        index = ((np.arange(50) + 0.5) * len(simulations) / 50).astype(int)
        members = simulations[index, :, np.arange(50)].T
    else:
        wet = np.argwhere(forcing.ssh[-1] > -10000)
        i, j = wet[np.random.default_rng(713).choice(len(wet), 50)].T
        ocean = forcing.slon[j] + 1j * forcing.slat[i]
        members = np.broadcast_to(ocean, (len(LEADS), 50))
    center = np.median(members.real, axis=1) + 1j * np.median(members.imag, axis=1)
    return center, members


def save(source, output, h, point, draws, forcing):
    output.mkdir(parents=True, exist_ok=True)
    indexes = {key: k for k, key in enumerate(h.buoy)}
    leads = {int(day): i for i, day in enumerate(LEADS)}
    pred = to_geo(point, h.ref[:, None])
    sims = to_geo(draws, h.ref[:, None, None])
    unknown = None
    with (
        (source / "targets.csv").open() as targets,
        (output / "point.csv").open("w", newline="") as single,
        (output / "ensemble.csv").open("w", newline="") as ensemble,
    ):
        best = csv.writer(single, lineterminator="\n")
        multi = csv.writer(ensemble, lineterminator="\n")
        best.writerow(("buoy", "day", "latitude", "longitude"))
        multi.writerow(("buoy", "day", "member", "latitude", "longitude"))
        for entry in csv.DictReader(targets):
            name, day = entry["buoy"], int(entry["day"])
            j = leads[day]
            if name in indexes:
                i = indexes[name]
                loc, members = pred[i, j], sims[i, j]
            else:
                if unknown is None:
                    unknown = unlocated_prior(sims, forcing)
                loc, members = unknown[0][j], unknown[1][j]
            best.writerow((name, day, f"{loc.imag:.7f}", f"{loc.real:.7f}"))
            for k, z in enumerate(members):
                multi.writerow((name, day, k, f"{z.imag:.7f}", f"{z.real:.7f}"))


def main(source, output):
    h = load_history(source)
    f = load_forcing(source, h.t)
    with np.load(ROOT / "calibration.npz", allow_pickle=False) as model:
        weights = dict(model)
    if len(h.ref):
        point, draws = forecast(h, f, weights)
    else:
        point = np.empty((0, len(LEADS)), complex)
        draws = np.empty((0, len(LEADS), 50), complex)
    save(source, output, h, point, draws, f)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
