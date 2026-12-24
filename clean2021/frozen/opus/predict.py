import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import csv
import json
import time
import traceback
from pathlib import Path

import numpy as np

from assimilate import evolved_correction
from choice import best_points
from drift import Covariance, Winds, ensemble, fit_response, observations
from inputs import great_circle_km, read_case, wrap_longitude
from ocean import Currents


def attempt(task, *arguments):
    try:
        return task(*arguments)
    except Exception:
        traceback.print_exc()
        return None


def at_rest(track, settings):
    recent = track[track[:, 0] >= track[-1, 0] - settings["rest_hours"] * 3600]
    if len(recent) < 8 or recent[-1, 0] - recent[0, 0] < 0.6 * settings["rest_hours"] * 3600:
        return False
    return great_circle_km(*np.median(recent[:, 1:], axis=0), recent[:, 1], recent[:, 2]).max() < settings["rest_km"]


def clouds(cutoff, tracks, leads, forcing, parameters):
    settings = parameters["settings"]
    gfs, gefs, snapshots = forcing
    last = np.array([track[-1, 1:] for track in tracks])
    winds = Winds(gfs, gefs, cutoff, settings, last[:, 0], last[:, 1])
    started, parts, share = time.monotonic(), [[] for _ in tracks], 1.0
    for number, member in enumerate(parameters["models"]):
        currents = Currents(snapshots, cutoff, member["smoothing_km"], member["wave_speed"])
        covariance = Covariance(member["covariance"])
        obs, slabs = observations(tracks, winds, currents, cutoff, settings)
        energy = currents.energy(obs["lat"], obs["lon"])
        response = fit_response(obs, energy, covariance, settings["response_mean"], settings["response_spread"])
        if len(energy) and not currents.empty:
            currents.correction = attempt(evolved_correction, currents, obs, energy, covariance, response, cutoff, settings["correction_days"])
        for buoy in range(len(tracks)):
            if not leads[buoy]:
                continue
            count = max(int(member["members"] * share), 40)
            part = attempt(ensemble, buoy, tracks, obs, energy, slabs, response, winds, currents, covariance, cutoff,
                           settings, leads[buoy], count, settings["seed"] + number)
            if part is not None and np.isfinite(part).all():
                parts[buoy].append(part)
            if time.monotonic() - started > settings["hurry_seconds"]:
                share = 0.1
    return [np.concatenate(p) if p else None for p in parts]


def forecast(folder, parameters):
    cutoff, history, targets, forcing = read_case(folder)
    settings = parameters["settings"]
    wanted = {}
    for buoy, _, lead in targets:
        wanted.setdefault(buoy, set()).add(lead)
    tracks = {b: t for b, t in history.items() if len(t)}
    centre = np.median([t[-1, 1:] for t in tracks.values()], axis=0) if tracks else forcing[0].middle()
    points, moving = {}, []
    for buoy in sorted(wanted):
        leads = sorted(wanted[buoy])
        if buoy not in tracks:
            points.update({(buoy, lead): tuple(centre) for lead in leads})
        elif at_rest(tracks[buoy], settings):
            points.update({(buoy, lead): tuple(tracks[buoy][-1, 1:]) for lead in leads})
        else:
            moving.append(buoy)
    rest = [b for b in sorted(tracks) if b not in wanted and not at_rest(tracks[b], settings)]
    if moving:
        order = moving + rest
        leads = [sorted(wanted[b]) if b in wanted else [] for b in order]
        everyone = None
        for sea in (forcing[2], {}):
            if not everyone or all(cloud is None for cloud in everyone):
                everyone = attempt(clouds, cutoff, [tracks[b] for b in order], leads, (*forcing[:2], sea), parameters)
        for buoy, lead, cloud in zip(moving, leads, everyone or [None] * len(moving)):
            places = None if cloud is None else attempt(best_points, cloud, lead, settings["blur"], settings["least_blur_km"])
            if places is None or not np.isfinite(places).all():
                places = np.repeat(tracks[buoy][-1:, 1:], len(lead), axis=0)
            points.update({(buoy, value): tuple(place) for value, place in zip(lead, places)})
    return [(buoy, day, *points[(buoy, lead)]) for buoy, day, lead in targets]


def main():
    source, destination = Path(sys.argv[1]), Path(sys.argv[2])
    parameters = json.loads((Path(__file__).resolve().parent / "parameters.json").read_text())
    rows = forecast(source, parameters)
    destination.mkdir(parents=True, exist_ok=True)
    with open(destination / "point.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["buoy", "day", "latitude", "longitude"])
        for buoy, day, lat, lon in rows:
            writer.writerow([buoy, day, f"{float(np.clip(lat, -90, 90)):.6f}", f"{float(wrap_longitude(lon)):.6f}"])


if __name__ == "__main__":
    main()
