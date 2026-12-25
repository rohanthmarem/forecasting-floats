import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "regions"), str(ROOT)]
sys.dont_write_bytecode = True

from figure import payload

SITE = ROOT / "post"
PUBLISHED = {
    "pair_best": "blended",
    "pair_even": "blended_by_speed",
    "opus_uncorrected": "opus_simulated",
    "opus_circle": "opus_circle",
    "astra_circle": "astra_circle",
    "stay_put_circle": "stay_put_circle",
    "straight_line_circle": "straight_line_circle",
    "stay_put_best": "stay_put_best_shape",
    "straight_line_best": "straight_line_best_shape",
}
TITLES = ["SPOT-1249", "Typical catch", "Typical miss"]


def sizes(summary):
    rows = []
    for key, name in PUBLISHED.items():
        for day, found in summary[key]["days"].items():
            low, high = found["coverage_interval"]
            rows.append(dict(method=name, day=int(day), mean_km2=found["mean_km2"], median_km2=found["median_km2"],
                             caught=found["coverage"], caught_low=low, caught_high=high))
    return pd.DataFrame(rows)


def checks():
    rows = pd.read_csv(ROOT / "regions/second-year.csv", dtype={"buoy": str})
    rows = rows[rows.method.isin(PUBLISHED)].assign(method=lambda table: table.method.map(PUBLISHED))
    return rows[["date", "buoy", "day", "speed", "method", "km2", "inside"]].sort_values(["date", "buoy", "day", "method"])


def main():
    data = payload()
    if [example["title"] for example in data["examples"]] != TITLES:
        raise ValueError("Example buoys changed")
    table, every = sizes(data["summary"]), checks()
    if len(every) != 5336 * len(PUBLISHED):
        raise ValueError("Checkpoint count changed")
    table.to_csv(SITE / "assets/results/zone-sizes.csv", index=False, float_format="%.6f")
    every.to_csv(SITE / "data/zones.csv", index=False, float_format="%.1f")
    areas = {name: {int(row.day): [round(row.mean_km2), row.caught] for row in rows.itertuples()} for name, rows in table.groupby("method")}
    out = {"examples": data["examples"], "areas": areas}
    (SITE / "assets/zone-data.js").write_text("window.ZONES=" + json.dumps(out, separators=(",", ":")) + ";\n")
    print(len(every), "rows", {name: days[10] for name, days in areas.items()})


if __name__ == "__main__":
    main()
