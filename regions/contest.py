import json
from pathlib import Path

from grade import RAW, load_plan
from measure import measure
from methods import LEADS, by_day, grade, limits_for, scores_of
from practice import contest_table, practice_table

HOME = Path(__file__).resolve().parent


def main():
    plan = load_plan()
    june, june_shapes = measure(practice_table(), 3)
    table, shapes = measure(contest_table(), 1)
    summary = {"checkpoints": len(table), "buoys": int(table.buoy.nunique()), "practice_checkpoints": len(june)}
    raw = grade(RAW, table, shapes, dict.fromkeys(map(str, LEADS), 0.9))
    options = {"uncorrected": raw}
    for name in ("pair_best", "opus_circle", "astra_circle", "stay_put_circle"):
        method = plan["methods"][name]
        limits = limits_for(method, scores_of(method, june, june_shapes), june, 0.9)
        summary.setdefault("june_limits", {})[name] = limits
        options[f"{name}, sized on June 2021"] = grade(method, table, shapes, limits)
        options[f"{name}, sized on Dec 2024 to Nov 2025"] = grade(method, table, shapes, plan["limits"][name]["0.9"])
    for name, rows in options.items():
        result = by_day(rows)
        summary[name] = {"coverage": float(rows.inside.mean()), "days": result.to_dict("index")}
        print(f"{name}: {rows.inside.mean():.3f}", {d: (round(r.coverage, 3), round(r.km2)) for d, r in result.iterrows()})
    (HOME / "contest.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
