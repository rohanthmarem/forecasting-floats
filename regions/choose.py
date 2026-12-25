import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from clouds import FROZEN, STORE, digest, fingerprint
from measure import ROOT, YEARS, measure, pins
from methods import LEADS, PINS, SPEEDS, by_day, candidates, even_candidates, grade, label, limits_for, scores_of

HOME = Path(__file__).resolve().parent
CODE = ("shapes.py", "measure.py", "methods.py", "choose.py", "grade.py", "clouds.py")
TARGETS = (0.5, 0.8, 0.9, 0.95)


def slice_shapes(shapes, mask):
    out = {"root": shapes["root"][mask]}
    for key, val in shapes.items():
        if key != "root":
            out[key] = {k: v[mask] for k, v in val.items()}
    return out


def held_out(method, table, shapes, target=0.9):
    parts = []
    for date in table.date.unique():
        rest = (table.date != date).to_numpy()
        default_spread = float(table[rest].spread.median())
        tr_scores = scores_of(method, table[rest], slice_shapes(shapes, rest), default_spread)
        limits = limits_for(method, tr_scores, table[rest], target)
        parts.append(grade(method, table[~rest], slice_shapes(shapes, ~rest), limits, default_spread))
    return pd.concat(parts)


def compare(table, shapes, methods):
    rows = []
    for method in methods:
        rows_out = held_out(method, table, shapes)
        result, speeds = by_day(rows_out), rows_out.groupby("speed").inside.mean()
        rows.append({"method": label(method), "spec": method, "coverage": result.coverage.mean(),
                     "typical_km2": float(np.exp(np.log(result.km2).mean())), **{f"day{d}": result.km2[d] for d in LEADS}, **speeds[list(SPEEDS)]})
    return pd.DataFrame(rows).sort_values("typical_km2").reset_index(drop=True)


def pick(ranking, keep):
    return next(spec for spec in ranking.spec if keep(spec))


def main():
    table, shapes = measure(pins(YEARS["first"]))
    print(len(table), "checkpoints,", int(table.spread.isna().sum()), "without a cloud")
    ranking = pd.concat([compare(table, shapes, candidates()), compare(table, shapes, even_candidates())], ignore_index=True)
    ranking.drop(columns="spec").to_csv(HOME / "first-year.csv", index=False)
    print(ranking.drop(columns="spec").round(3).to_string())
    if "lock" not in sys.argv:
        return
    shared = ranking[[not spec.get("even") for spec in ranking.spec]]
    chosen = {f"{pin}_circle": pick(shared, lambda s: s["kind"] == "circle" and s["pin"] == pin and s["power"] == 0) for pin in PINS}
    chosen |= {f"{pin}_best": pick(shared, lambda s: s["pin"] == pin) for pin in PINS}
    chosen["pair_spread_circle"] = pick(shared, lambda s: s["pin"] == "pair" and s["kind"] == "circle" and s["by"] == "spread")
    chosen["opus_cloud"] = pick(shared, lambda s: s["kind"] == "cloud")
    chosen["pair_even"] = pick(ranking, lambda s: s.get("even"))
    default_spread = float(table.spread.median())
    limits = {name: {str(t): limits_for(m, scores_of(m, table, shapes, default_spread), table, t) for t in TARGETS} for name, m in chosen.items()}
    plan = {"calibration_dates": YEARS["first"], "test_dates": YEARS["second"], "default_spread": default_spread,
            "methods": chosen, "limits": limits,
            "code": {name: digest(HOME / name) for name in CODE}, "forecaster": fingerprint(FROZEN),
            "clouds": {f"{d}.npz": digest(STORE / f"{d}.npz") for d in YEARS["first"]}}
    (HOME / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("locked", digest(HOME / "plan.json"))


if __name__ == "__main__":
    main()
