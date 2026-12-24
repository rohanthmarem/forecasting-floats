import numpy as np

import engine
import summary
from inputs import load_case
from refine import refine_flow
from tracks import KM

MEMBERS = 50


def fixed_track(case, b, rng):
    middle = case["anchored"][b]
    lat = case["mid_lat"][b] if middle else case["last_lat"][b]
    lon = case["mid_lon"][b] if middle else case["last_lon"][b]
    size = 0.05 + 0.5 * min(case["noise"][b], 2.0)
    jitter = rng.standard_normal((MEMBERS, 5, 2)) * size / KM
    point = np.tile([lat, lon], (5, 1))
    return point, point[None] + jitter / np.array([1.0, np.cos(np.radians(lat))])


def evolved(case, p, state, mix):
    try:
        flow = refine_flow(case, p, state, mix)
    except Exception:
        return state
    return {**state, "flow": flow} if np.isfinite(flow).all() else state


def simulate(case, settings):
    paths = []
    for index, params in enumerate(settings["members"]):
        p = engine.pack(params)
        state = engine.assimilate(case, p, every=settings["every"], old=settings["old"], stride=settings["stride"])
        state = evolved(case, p, state, settings["mix"])
        paths.append(engine.forecast(case, p, state, settings["size"] + 1, settings["step_hours"], seed=100 + index)[:, 1:])
    return paths


def thin(paths):
    pairs = MEMBERS // 2
    picks = []
    for j in range(pairs):
        group = paths[j % len(paths)]
        half = group.shape[1] // 2
        rank = int((j + 0.5) / pairs * half)
        picks += [group[:, rank], group[:, half + rank]]
    return np.stack(picks, 1)


def widen(crowd, centre, factor, tail, rng):
    pairs = crowd.shape[1] // 2
    stretch = np.exp(tail * rng.standard_normal((len(crowd), pairs)) - 0.5 * tail**2)
    away = crowd - centre[:, None]
    return centre[:, None] + away * np.repeat(stretch, 2, axis=1)[:, :, None, None] * np.asarray(factor)[None, None, :, None]


def predict_all(folder, names, settings):
    case = load_case(folder, names)
    rng = np.random.default_rng(7)
    if case["moving"].any():
        paths = simulate(case, settings)
        centre = summary.centres(np.concatenate(paths, 1), first=0)
        crowd = widen(thin(paths), centre, settings["spread"], settings["tail"], rng)
    points, members = {}, {}
    for b, name in enumerate(case["names"]):
        points[name], members[name] = (centre[b], crowd[b]) if case["moving"][b] else fixed_track(case, b, rng)
    return points, members
