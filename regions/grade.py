import json
from pathlib import Path

import numpy as np
import pandas as pd

from clouds import FROZEN, digest, fingerprint
from measure import ROOT, YEARS, measure, pins
from methods import LEADS, SPEEDS, by_day, grade, outline, scores_of

HOME = Path(__file__).resolve().parent
RAW = {"kind": "cloud", "pin": "opus", "smoothing": 1.0, "stretch": 1.0}


def load_plan():
    plan = json.loads((HOME / "plan.json").read_text())
    assert plan["code"] == {name: digest(HOME / name) for name in plan["code"]}
    assert plan["forecaster"] == fingerprint(FROZEN) and plan["test_dates"] == YEARS["second"]
    return plan


def bootstrap(dated, block=1, draws=4000):
    dated = np.asarray(dated, float)
    rng = np.random.default_rng(0)
    n = len(dated)
    if block <= 1:
        picks = rng.integers(0, n, (draws, n))
        means = dated[picks].mean(1)
    else:
        blocks = np.array([dated[i:i + block] for i in range(n - block + 1)])
        k = int(np.ceil(n / block))
        picks = rng.integers(0, len(blocks), (draws, k))
        means = blocks[picks].reshape(draws, -1)[:, :n].mean(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def interval(rows, column, equal_days=False, block=1, draws=4000):
    if equal_days:
        dated = rows.groupby(["date", "day"])[column].mean().groupby("date").mean().sort_index().to_numpy()
    else:
        dated = rows.groupby("date")[column].mean().sort_index().to_numpy()
    return bootstrap(dated, block=block, draws=draws)


def load_meta():
    name_map = {}
    for p in sorted((ROOT / "headtohead/private/names").glob("*.csv")):
        for r in pd.read_csv(p, dtype=str).itertuples():
            name_map[(p.stem, r.buoy)] = r.platform_code
    y1 = pins(YEARS["first"])
    y1_real = {name_map.get((d, b)) for d, b in zip(y1.date, y1.buoy)}
    cohort = pd.read_csv(ROOT / "headtohead/store/test/cohort.csv", dtype={"buoy": str})[["date", "buoy", "start_lat", "start_lon"]]
    return name_map, y1_real, cohort


def summarize(rows, name_map=None, y1_real=None, cohort=None):
    out = {}
    for day in LEADS:
        part = rows[rows.day == day]
        out[day] = {"coverage": float(by_day(part).coverage[day]), "coverage_interval": interval(part, "inside"),
                    "coverage_block3": interval(part, "inside", block=3),
                    "mean_km2": float(by_day(part).km2[day]), "mean_interval": interval(part, "km2"), "median_km2": float(part.km2.median()),
                    "radius_km": float(np.sqrt(part.km2.median() / np.pi))}
    speeds = {speed: {"coverage": float(part.groupby("date").inside.mean().mean()),
                      "interval": interval(part, "inside"), "block3": interval(part, "inside", block=3)}
              for speed, part in rows.groupby("speed")}
    res = {"days": out, "speeds": speeds, "coverage": float(by_day(rows).coverage.mean()),
           "coverage_pooled": float(rows.inside.mean()),
           "coverage_interval": interval(rows, "inside", equal_days=True),
           "coverage_block3": interval(rows, "inside", equal_days=True, block=3)}
    if name_map is not None and y1_real is not None and cohort is not None:
        meta = rows.merge(cohort, on=["date", "buoy"], how="left")
        meta["real_buoy"] = [name_map.get((d, b)) for d, b in zip(meta.date, meta.buoy)]
        meta["novelty"] = np.where(meta.real_buoy.isin(y1_real), "repeat_Y1", "new_Y2")
        meta["month"] = pd.to_datetime(meta.date).dt.month
        meta["season"] = np.where(meta.month.isin([12, 1, 2]), "DJF",
                                  np.where(meta.month.isin([3, 4, 5]), "MAM",
                                           np.where(meta.month.isin([6, 7, 8]), "JJA", "SON")))
        meta["lat_band"] = pd.cut(meta.start_lat, [19, 30, 38, 53], labels=["20-30N", "30-38N", "38-52N"]).astype(str)
        res["novelty"] = {nv: {"coverage": float(p.inside.mean()), "n": int(len(p)),
                               "fast_coverage": float(p[p.speed == "fast"].inside.mean()), "fast_n": int((p.speed == "fast").sum())}
                          for nv, p in meta.groupby("novelty")}
        res["seasons"] = {s: {"coverage": float(p.inside.mean()), "n": int(len(p))} for s, p in meta.groupby("season")}
        res["lat_bands"] = {lb: {"coverage": float(p.inside.mean()), "n": int(len(p)), "d10_km2": float(p[p.day == 10].km2.mean())}
                            for lb, p in meta.groupby("lat_band")}
    return res


def oracle_d10(method, table, shapes, default_spread):
    if method["kind"] == "cloud":
        return None
    sc = scores_of(method, table, shapes, default_spread)
    d10 = (table.day == 10).to_numpy()
    det = np.abs(np.linalg.det(outline(method, table, shapes, default_spread)))
    if method.get("even"):
        sp = np.array(SPEEDS)[np.digitize(table.mobility_km, [29, 50], right=True)]
        areas = []
        for s in SPEEDS:
            mask = d10 & (sp == s)
            q90 = np.quantile(sc[mask], 0.90)
            areas.extend(np.pi * q90 ** 2 * det[mask])
        return float(np.mean(areas))
    q90 = np.quantile(sc[d10], 0.90)
    return float(np.mean(np.pi * q90 ** 2 * det[d10]))


def main():
    plan = load_plan()
    default_spread = plan.get("default_spread")
    table, shapes = measure(pins(YEARS["second"]))
    print(len(table), "checkpoints,", int(table.spread.isna().sum()), "without a cloud")
    name_map, y1_real, cohort = load_meta()
    summary, kept = {}, []
    entries = [(name, method, target, limits) for name, method in plan["methods"].items() for target, limits in plan["limits"][name].items()]
    entries += [("opus_uncorrected", RAW, str(t), dict.fromkeys(map(str, LEADS), t)) for t in (0.5, 0.8, 0.9, 0.95)]
    for name, method, target, limits in entries:
        rows = grade(method, table, shapes, limits, default_spread)
        info = summarize(rows, name_map, y1_real, cohort)
        if target == "0.9":
            orc = oracle_d10(method, table, shapes, default_spread)
            if orc is not None:
                info["oracle_d10_km2"] = orc
            kept.append(rows.assign(method=name))
        summary.setdefault(name, {})[target] = info
    pd.concat(kept).to_csv(HOME / "second-year.csv", index=False, float_format="%.6g")
    (HOME / "summary.json").write_text(json.dumps(summary, indent=1))
    for name, targets in summary.items():
        best = targets["0.9"]
        print(name, round(best["coverage"], 3), np.round(best["coverage_interval"], 3), np.round(best["coverage_block3"], 3),
              {d: (round(v["coverage"], 3), round(v["mean_km2"])) for d, v in best["days"].items()},
              {speed: round(v["coverage"], 3) for speed, v in best["speeds"].items()})


if __name__ == "__main__":
    main()
