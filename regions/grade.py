import json
from pathlib import Path

import numpy as np
import pandas as pd

from clouds import FROZEN, digest, fingerprint
from measure import YEARS, measure, pins
from methods import LEADS, by_day, grade

HOME = Path(__file__).resolve().parent
RAW = {"kind": "cloud", "pin": "opus", "smoothing": 1.0, "stretch": 1.0}


def load_plan():
    plan = json.loads((HOME / "plan.json").read_text())
    assert plan["code"] == {name: digest(HOME / name) for name in plan["code"]}
    assert plan["forecaster"] == fingerprint(FROZEN) and plan["test_dates"] == YEARS["second"]
    return plan


def interval(rows, column, draws=4000):
    dated = rows.groupby("date")[column].mean().to_numpy()
    picks = np.random.default_rng(0).integers(0, len(dated), (draws, len(dated)))
    return np.quantile(dated[picks].mean(1), [0.025, 0.975]).tolist()


def summarize(rows):
    out = {}
    for day in LEADS:
        part = rows[rows.day == day]
        out[day] = {"coverage": float(by_day(part).coverage[day]), "coverage_interval": interval(part, "inside"),
                    "mean_km2": float(by_day(part).km2[day]), "mean_interval": interval(part, "km2"), "median_km2": float(part.km2.median()),
                    "radius_km": float(np.sqrt(part.km2.median() / np.pi))}
    speeds = {speed: {"coverage": float(part.groupby("date").inside.mean().mean()), "interval": interval(part, "inside")} for speed, part in rows.groupby("speed")}
    return {"days": out, "speeds": speeds, "coverage": float(by_day(rows).coverage.mean()), "coverage_interval": interval(rows, "inside")}


def main():
    plan = load_plan()
    table, shapes = measure(pins(YEARS["second"]))
    print(len(table), "checkpoints,", int(table.spread.isna().sum()), "without a cloud")
    summary, kept = {}, []
    entries = [(name, method, target, limits) for name, method in plan["methods"].items() for target, limits in plan["limits"][name].items()]
    entries += [("opus_uncorrected", RAW, str(t), dict.fromkeys(map(str, LEADS), t)) for t in (0.5, 0.8, 0.9, 0.95)]
    for name, method, target, limits in entries:
        rows = grade(method, table, shapes, limits)
        summary.setdefault(name, {})[target] = summarize(rows)
        if target == "0.9":
            kept.append(rows.assign(method=name))
    pd.concat(kept).to_csv(HOME / "second-year.csv", index=False, float_format="%.6g")
    (HOME / "summary.json").write_text(json.dumps(summary, indent=1))
    for name, targets in summary.items():
        best = targets["0.9"]
        print(name, round(best["coverage"], 3), np.round(best["coverage_interval"], 3), {d: (round(v["coverage"], 3), round(v["mean_km2"])) for d, v in best["days"].items()},
              {speed: round(v["coverage"], 3) for speed, v in best["speeds"].items()})


if __name__ == "__main__":
    main()
