import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from replay import distances
from trial_figures import trial_figures
from tracks import CUTOFF, DAY, HOUR, LEADS, eligible, load_tracks

START = CUTOFF - 20 * DAY
BOX = (-90.0, 12.0, 8.0, 60.0)


def topology_rings(path):
    topo = json.loads(path.read_text())
    sx, sy = topo["transform"]["scale"]
    tx, ty = topo["transform"]["translate"]
    arcs = []
    for arc in topo["arcs"]:
        steps = np.cumsum(np.array(arc), axis=0)
        arcs.append(np.column_stack([steps[:, 0] * sx + tx, steps[:, 1] * sy + ty]))

    def ring(indexes):
        parts = []
        for index in indexes:
            line = arcs[index] if index >= 0 else arcs[~index][::-1]
            parts.append(line if not parts else line[1:])
        return np.concatenate(parts)

    for geometry in topo["objects"]["land"]["geometries"]:
        polygons = [geometry["arcs"]] if geometry["type"] == "Polygon" else geometry["arcs"]
        for polygon in polygons:
            for indexes in polygon:
                yield ring(indexes)


def clip(points, axis, limit, keep_greater):
    def inside(p):
        return p[axis] >= limit if keep_greater else p[axis] <= limit

    out = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        if inside(a):
            out.append(a)
        if inside(a) != inside(b):
            share = (limit - a[axis]) / (b[axis] - a[axis])
            out.append(a + share * (b - a))
    return np.array(out)


def coastline():
    west, south, east, north = BOX
    rings = []
    for ring in topology_rings(ROOT / "post-src/countries-50m.json"):
        for axis, limit, greater in [(0, west, True), (0, east, False), (1, south, True), (1, north, False)]:
            if len(ring):
                ring = clip(ring, axis, limit, greater)
        if len(ring) >= 4:
            rings.append([int(v) for v in np.round(ring * 100).ravel()])
    return rings


def sample(track, times):
    lon = np.interp(times, track.t, track.z.real)
    lat = np.interp(times, track.t, track.z.imag)
    count = int(np.searchsorted(times, track.t[-1] + HOUR, side="right"))
    pairs = np.round(np.column_stack([lon, lat])[:count] * 1000).astype(int)
    return pairs.ravel().tolist()


def contest():
    tracks = load_tracks(ROOT / "data/competition.csv")
    rows = defaultdict(list)
    for row in csv.DictReader(open(ROOT / "clean2021/results/opus_checkpoints.csv")):
        rows[row["spotterId"]].append(row)
    locked = pd.read_csv(ROOT / "clean2021/predictions/opus.csv", dtype={"spotterId": str}).set_index("spotterId")
    times = START + np.arange(0, 241) * 3 * HOUR
    buoys = []
    for name, track in tracks.items():
        if not eligible(track, CUTOFF):
            continue
        path = locked.loc[name].to_numpy()
        forecast = [[round((lon + 180) % 360 - 180, 4), round(lat, 4)] for lat, lon in zip(path[::2], path[1::2])]
        checks = [
            dict(day=int(r["day"]), km=round(float(r["km"]), 1), points=int(r["points"]),
                 at=[round(float(r["actual_lon"]), 4), round(float(r["actual_lat"]), 4)])
            for r in rows[name]
        ]
        now = track.z[track.t.searchsorted(CUTOFF) - 1]
        moved = float(distances(np.array([now]), track.z[-1:])[0])
        buoys.append(dict(id=name, path=sample(track, times), forecast=forecast, checks=checks,
                          total=sum(c["points"] for c in checks), moved=round(moved)))
    if len(buoys) != 88 or sum(b["total"] for b in buoys) != 574:
        raise ValueError("Contest totals changed")
    return buoys


if __name__ == "__main__":
    data = dict(leads=LEADS.tolist(), coast=coastline(), buoys=contest(), scores=trial_figures())
    (ROOT / "post/assets/data.js").write_text("window.FLOATS=" + json.dumps(data, separators=(",", ":")) + ";\n")
