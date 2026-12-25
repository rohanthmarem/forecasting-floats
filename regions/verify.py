import json
from pathlib import Path

from measure import CLOUDS, ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from scipy.stats import gaussian_kde

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
SAMPLE, DRAWS = 1200, 4000
EARTH_KM = 6371.0088


def bearing_offset(lat0, lon0, lat, lon):
    a, b, turn = np.radians(lat0), np.radians(lat), np.radians(lon - lon0)
    gap = 2 * EARTH_KM * np.arcsin(np.sqrt(np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(turn / 2) ** 2))
    heading = np.arctan2(np.sin(turn) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(turn))
    return np.stack([gap * np.sin(heading), gap * np.cos(heading)])


def cylinder(lat, lon, lat0, lon0):
    shrink = np.cos(np.radians(lat0))
    return np.stack([EARTH_KM * np.radians(np.asarray(lon) - lon0) * shrink, EARTH_KM * (np.sin(np.radians(lat)) - np.sin(np.radians(lat0))) / shrink])


def recompute(job):
    date, rows, power, limits = job
    with np.load(CLOUDS / f"{date}.npz") as saved:
        clouds = dict(zip(saved["buoys"].tolist(), saved["clouds"].astype(float)))
    out = []
    for row in rows.itertuples():
        if row.buoy not in clouds:
            continue
        cloud = clouds[row.buoy][:, row.day // 2 - 1]
        lat0, lon0 = cloud.mean(0)
        points = cylinder(cloud[:, 0], cloud[:, 1], lat0, lon0)
        shape = fractional_matrix_power(np.cov(points), power)
        pin = np.array([(row.opus_lat + row.astra_lat) / 2, (row.opus_lon + row.astra_lon) / 2])
        offset = bearing_offset(*pin, row.truth_lat, row.truth_lon)
        limit = limits[str(row.day)]
        zone = offset @ np.linalg.solve(shape, offset) <= limit ** 2, np.pi * limit ** 2 * np.sqrt(np.linalg.det(shape))
        raw = np.nan, np.nan
        if row.sampled:
            density = gaussian_kde(points)
            drawn = density(density.resample(DRAWS, seed=row.Index))
            edge = np.quantile(drawn, 0.1)
            raw = float(density(cylinder(row.truth_lat, row.truth_lon, lat0, lon0)[:, None])[0] >= edge), float(np.mean((drawn >= edge) / drawn))
        out.append((date, row.buoy, row.day, *zone, *raw))
    return out


def compare(name, check, inside, area):
    ratio = check[area] / check.km2
    print(f"{name}: {len(check)} checkpoints, coverage {check.inside.mean():.4f} saved, {check[inside].mean():.4f} recomputed, "
          f"same verdict {(check.inside == check[inside].astype(bool)).mean():.4f}, area ratio median {ratio.median():.4f}, 5th to 95th {ratio.quantile(.05):.3f} to {ratio.quantile(.95):.3f}")


def main():
    plan = json.loads((HOME / "plan.json").read_text())
    method = plan["methods"]["pair_best"]
    assert (method["kind"], method["pin"]) == ("ellipse", "pair")
    truth = pd.read_csv(ROOT / "headtohead/store/test/truth.csv", dtype={"buoy": str})
    points = [pd.concat([pd.read_csv(ROOT / f"clean2021/predictions/{pin}/{d}/point.csv", dtype={"buoy": str}).assign(date=d) for d in plan["test_dates"]])
              .rename(columns={"latitude": f"{pin}_lat", "longitude": f"{pin}_lon"}) for pin in ("opus", "astra")]
    rows = truth[truth.date.isin(plan["test_dates"])].merge(points[0], on=["date", "buoy", "day"]).merge(points[1], on=["date", "buoy", "day"])
    rows["sampled"] = rows.index.isin(rows.sample(SAMPLE, random_state=0).index)
    with ProcessPoolExecutor(4) as pool:
        jobs = [(d, r, method["power"], plan["limits"]["pair_best"]["0.9"]) for d, r in rows.groupby("date")]
        found = [x for part in pool.map(recompute, jobs) for x in part]
    again = pd.DataFrame(found, columns=["date", "buoy", "day", "zone_in", "zone_km2", "raw_in", "raw_km2"])
    saved = pd.read_csv(HOME / "second-year.csv", dtype={"buoy": str}).dropna(subset="km2")
    for name, inside, area in (("pair_best", "zone_in", "zone_km2"), ("opus_uncorrected", "raw_in", "raw_km2")):
        check = saved[saved.method == name].merge(again.dropna(subset=inside), on=["date", "buoy", "day"], validate="one_to_one")
        compare(name, check, inside, area)


if __name__ == "__main__":
    main()
