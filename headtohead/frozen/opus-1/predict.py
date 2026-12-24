import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["NUMBA_NUM_THREADS"] = str(max(1, min(8, os.cpu_count() or 1)))

from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import json
import signal
import traceback

import numpy as np
import pandas as pd

LEADS = (2, 4, 6, 8, 10)
MEMBERS = 50
TIME_LIMIT_SECONDS = 1500
REPEAT_SECONDS = 5


def read_targets(folder):
    table = pd.read_csv(folder / "targets.csv", dtype={"buoy": str})
    table["day"] = pd.to_numeric(table["day"], errors="coerce").round().astype(int)
    return table[["buoy", "day"]].drop_duplicates()


def last_positions(folder):
    table = pd.read_csv(folder / "history.csv", dtype={"buoy": str})
    for column in ("epoch", "latitude", "longitude"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.dropna().sort_values(["buoy", "epoch"], kind="stable")
    return table.groupby("buoy")[["latitude", "longitude"]].last()


def persistence(folder, names):
    last = last_positions(folder)
    growth = np.array([20.0, 36.0, 50.0, 62.0, 74.0])
    rng = np.random.default_rng(1)
    points, members = {}, {}
    for name in names:
        if name not in last.index:
            continue
        lat, lon = last.loc[name]
        noise = rng.standard_normal((MEMBERS, 1, 2)) * growth[None, :, None] / 111.2
        points[name] = np.tile([lat, lon], (len(LEADS), 1))
        members[name] = points[name][None] + noise / np.array([1.0, np.cos(np.radians(lat))])
    return points, members


def write(folder, targets, points, members):
    rows, crowd = [], []
    for name, day in targets.itertuples(index=False):
        if name not in points or day not in LEADS:
            continue
        k = LEADS.index(day)
        lat, lon = points[name][k]
        rows.append((name, day, round(float(lat), 6), round(float(lon), 6)))
        crowd.extend((name, day, m, round(float(a), 6), round(float(b), 6)) for m, (a, b) in enumerate(members[name][:, k]))
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["buoy", "day", "latitude", "longitude"]).to_csv(folder / "point.csv", index=False)
    pd.DataFrame(crowd, columns=["buoy", "day", "member", "latitude", "longitude"]).to_csv(folder / "ensemble.csv", index=False)


def sane(points, members, base):
    for name in list(points):
        track = np.asarray(points[name], dtype=float)
        good = np.isfinite(track).all() and np.isfinite(members[name]).all() and (np.abs(track[:, 0]) <= 89).all() and (np.abs(track[:, 1]) <= 200).all()
        if not good and name in base[0]:
            points[name], members[name] = base[0][name], base[1][name]
    return points, members


class OutOfTime(BaseException):
    pass


def out_of_time(signum, frame):
    raise OutOfTime("time limit reached")


def main():
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    targets = read_targets(source)
    names = sorted(targets["buoy"].unique())
    base = persistence(source, names)
    write(output, targets, *base)
    signal.signal(signal.SIGALRM, out_of_time)
    signal.setitimer(signal.ITIMER_REAL, TIME_LIMIT_SECONDS, REPEAT_SECONDS)
    try:
        from model import predict_all

        points, members = sane(*predict_all(source, names, json.loads((HERE / "params.json").read_text())), base)
    except (Exception, OutOfTime):
        signal.setitimer(signal.ITIMER_REAL, 0)
        traceback.print_exc()
        return
    signal.setitimer(signal.ITIMER_REAL, 0)
    write(output, targets, {**base[0], **points}, {**base[1], **members})


if __name__ == "__main__":
    main()
