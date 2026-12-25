import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "regions"))
from shapes import MASSES, Cloud, middle_of, to_km

CLOUDS = ROOT / "regions/clouds"
STRETCHES = np.round(np.arange(1.0, 2.01, 0.1), 1)
SMOOTHINGS = (0.5, 1.0)
DATES = json.loads((ROOT / "clean2021/protocol.json").read_text())["dates"]
YEARS = {"first": DATES[:12], "second": DATES[12:]}
KEY = ["date", "buoy", "day"]


def pins(dates):
    table = pd.read_csv(ROOT / "post/data/monthly-checkpoints.csv", dtype={"buoy": str})
    table = table[table.date.isin(dates) & table.moving & table.scored]
    table = table.set_index(KEY + ["mobility_km", "truth_lat", "truth_lon", "method"])[["latitude", "longitude"]].unstack()
    places = {pin: table.xs(pin, axis=1, level="method").to_numpy() for pin in ("opus", "astra", "straight_line", "stay_put")}
    return add_pins(table.index.to_frame(index=False), places).sort_values(KEY).reset_index(drop=True)


def add_pins(table, places):
    if "astra" in places:
        places = places | {"pair": middle_of(places["opus"], places["astra"])}
    for pin, place in places.items():
        offset = to_km(table.truth_lat, table.truth_lon, *place.T)
        table = table.assign(**{f"{pin}_lat": place[:, 0], f"{pin}_lon": place[:, 1], f"{pin}_east": offset[:, 0], f"{pin}_north": offset[:, 1]})
    return table


def measure_start(job):
    date, rows = job
    with np.load(CLOUDS / f"{date}.npz") as saved:
        clouds = dict(zip(saved["buoys"].tolist(), saved["clouds"].astype(float)))
    count, root = len(rows), np.full((len(rows), 2, 2), np.nan)
    shapes = {s: {"level": np.full((count, len(STRETCHES)), np.nan), "area": np.full((count, len(MASSES)), np.nan)} for s in SMOOTHINGS}
    for i, row in enumerate(rows.itertuples()):
        if row.buoy not in clouds:
            continue
        for smoothing, found in shapes.items():
            cloud = Cloud(clouds[row.buoy][:, row.day // 2 - 1], smoothing)
            root[i] = cloud.root
            found["area"][i] = cloud.areas()
            found["level"][i] = [cloud.level(row.truth_lat, row.truth_lon, stretch) for stretch in STRETCHES]
    return root, shapes


def measure(table, workers=4):
    jobs = list(table.groupby("date", sort=True))
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(measure_start, jobs))
    ordered = pd.concat([rows for _, rows in jobs], ignore_index=True)
    shapes = {s: {k: np.concatenate([p[1][s][k] for p in parts]) for k in ("level", "area")} for s in SMOOTHINGS}
    shapes["root"] = np.concatenate([p[0] for p in parts])
    return ordered.assign(spread=np.sqrt(shapes["root"][:, 0, 0] * shapes["root"][:, 1, 1])), shapes
