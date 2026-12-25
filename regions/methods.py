from itertools import product

import numpy as np
import pandas as pd

from measure import MASSES, SMOOTHINGS, STRETCHES

LEADS = (2, 4, 6, 8, 10)
PINS = ("opus", "astra", "pair", "straight_line", "stay_put")
POWERS = (0.0, 0.25, 0.5, 0.75, 1.0)
SPEEDS = ("slow", "medium", "fast")


def bar(scores, target):
    ordered = np.sort(np.asarray(scores, float))
    rank = int(np.ceil((len(ordered) + 1) * target)) - 1
    return float(ordered[rank]) if rank < len(ordered) else np.inf


def candidates():
    for pin, power in product(PINS, POWERS):
        yield {"kind": "circle", "pin": pin, "by": "movement", "power": power}
    for kind, pin, power in product(("circle", "ellipse"), ("opus", "pair"), POWERS[1:]):
        yield {"kind": kind, "pin": pin, "by": "spread", "power": power}
    for smoothing, stretch in product(SMOOTHINGS, STRETCHES):
        yield {"kind": "cloud", "pin": "opus", "smoothing": smoothing, "stretch": float(stretch)}


def even_candidates():
    for method in candidates():
        if method["pin"] == "pair":
            yield method | {"even": True}


def label(method):
    return " ".join(str(v) for v in method.values())


def groups_of(method, table):
    days = table.day.astype(str)
    if not method.get("even"):
        return days
    return days + " " + np.array(SPEEDS)[np.digitize(table.mobility_km, [29, 50], right=True)]


def outline(method, table, shapes, default_spread=None):
    circle = np.broadcast_to(np.eye(2), (len(table), 2, 2))
    if method["by"] == "movement":
        return circle * (table.mobility_km.clip(lower=1).to_numpy() ** method["power"])[:, None, None]
    fallback = float(table.spread.median()) if default_spread is None else float(default_spread)
    root = np.where(np.isnan(shapes["root"]), circle * fallback, shapes["root"])
    if method["kind"] == "circle":
        return circle * (np.sqrt(np.linalg.det(root)) ** method["power"])[:, None, None]
    sizes, axes = np.linalg.eigh(root @ root.transpose(0, 2, 1))
    return axes * sizes[:, None, :] ** (method["power"] / 2)


def scores_of(method, table, shapes, default_spread=None):
    if method["kind"] == "cloud":
        level = shapes[method["smoothing"]]["level"][:, STRETCHES.tolist().index(method["stretch"])]
        return np.where(np.isnan(level), np.inf, level)
    offset = table[[f"{method['pin']}_east", f"{method['pin']}_north"]].to_numpy()
    return np.linalg.norm(np.linalg.solve(outline(method, table, shapes, default_spread), offset[..., None])[..., 0], axis=1)


def areas_of(method, table, shapes, limits, default_spread=None):
    limit = groups_of(method, table).map(limits).to_numpy()
    if method["kind"] == "cloud":
        curves = shapes[method["smoothing"]]["area"]
        return np.array([np.interp(q, MASSES, curve) for q, curve in zip(limit, curves)]) * method["stretch"] ** 2
    return np.pi * limit ** 2 * np.abs(np.linalg.det(outline(method, table, shapes, default_spread)))


def limits_for(method, scores, table, target):
    return pd.Series(scores).groupby(groups_of(method, table).to_numpy()).apply(bar, target).to_dict()


def grade(method, table, shapes, limits, default_spread=None):
    scores = scores_of(method, table, shapes, default_spread)
    speed = np.array(SPEEDS)[np.digitize(table.mobility_km, [29, 50], right=True)]
    return pd.DataFrame({"date": table.date, "buoy": table.buoy, "day": table.day, "mobility_km": table.mobility_km, "speed": speed,
                         "inside": scores <= groups_of(method, table).map(limits).to_numpy(),
                         "km2": areas_of(method, table, shapes, limits, default_spread)})


def by_day(rows):
    dated = rows.groupby(["day", "date"]).agg(coverage=("inside", "mean"), km2=("km2", "mean"))
    return dated.groupby("day").mean()
