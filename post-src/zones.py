import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "regions"), str(ROOT)]
sys.dont_write_bytecode = True

from figure import payload

SITE = ROOT / "post"
PUBLISHED_OOD = {
    "pair_best": "blended",
    "pair_even": "blended_by_speed",
    "pair_spread_circle": "blended_spread_circle",
    "pair_circle": "blended_circle",
    "opus_best": "opus_best_shape",
    "opus_circle": "opus_circle",
    "astra_circle": "astra_circle",
    "opus_cloud": "opus_calibrated_cloud",
    "opus_uncorrected": "opus_simulated",
    "stay_put_circle": "stay_put_circle",
    "stay_put_best": "stay_put_best_shape",
    "straight_line_circle": "straight_line_circle",
    "straight_line_best": "straight_line_best_shape",
}
PUBLISHED_INDOMAIN = {
    "pair1_best": "indomain_blended",
    "pair1_even": "indomain_blended_by_speed",
    "pair1_spread_circle": "indomain_blended_spread_circle",
    "pair1_circle": "indomain_blended_circle",
    "opus1_best": "indomain_opus_best_shape",
    "astra1_best": "indomain_astra_best_shape",
    "opus1_circle": "indomain_opus_circle",
    "astra1_circle": "indomain_astra_circle",
    "both_uncorrected_ellipse": "indomain_raw_100_ellipse",
    "opus1_uncorrected_ellipse": "indomain_opus_raw_ellipse",
    "astra1_uncorrected_ellipse": "indomain_astra_raw_ellipse",
}
TITLES = ["SPOT-1249", "Typical catch", "Typical miss"]


def sizes(summary, mapping, suite):
    rows = []
    for key, name in mapping.items():
        entry = summary[key]["0.9"] if "0.9" in summary[key] else summary[key]
        oracle = entry.get("oracle_d10_km2")
        for day_k, found in entry["days"].items():
            day = int(day_k)
            low, high = found["coverage_interval"]
            b_low, b_high = found.get("coverage_block3", (low, high))
            rows.append(dict(suite=suite, method=name, day=day, mean_km2=found["mean_km2"], median_km2=found["median_km2"],
                             caught=found["coverage"], caught_low=low, caught_high=high,
                             caught_block3_low=b_low, caught_block3_high=b_high,
                             oracle90_km2=oracle if day == 10 else None))
    return pd.DataFrame(rows)


def checks(csv_path, mapping):
    rows = pd.read_csv(csv_path, dtype={"buoy": str})
    rows = rows[rows.method.isin(mapping)].assign(method=lambda table: table.method.map(mapping))
    return rows[["date", "buoy", "day", "speed", "method", "km2", "inside"]].sort_values(["date", "buoy", "day", "method"])


def main():
    data = payload()
    if [example["title"] for example in data["examples"]] != TITLES:
        raise ValueError("Example buoys changed")
    indomain_summary = json.loads((ROOT / "regions/indomain-summary.json").read_text())
    table = pd.concat([
        sizes(data["summary"], PUBLISHED_OOD, "june2021_ood"),
        sizes(indomain_summary, PUBLISHED_INDOMAIN, "headtohead_indomain"),
    ], ignore_index=True)
    ood_every = checks(ROOT / "regions/second-year.csv", PUBLISHED_OOD)
    in_every = checks(ROOT / "regions/indomain-second-year.csv", PUBLISHED_INDOMAIN)
    if len(ood_every) != 5336 * len(PUBLISHED_OOD):
        raise ValueError("OOD checkpoint count changed")
    if len(in_every) != 5336 * len(PUBLISHED_INDOMAIN):
        raise ValueError("In-domain checkpoint count changed")
    table.to_csv(SITE / "assets/results/zone-sizes.csv", index=False, float_format="%.6f")
    ood_every.to_csv(SITE / "data/zones.csv", index=False, float_format="%.1f")
    in_every.to_csv(SITE / "data/indomain-zones.csv", index=False, float_format="%.1f")
    areas = {name: {int(row.day): [round(row.mean_km2), row.caught] for row in rows.itertuples()} for name, rows in table.groupby("method")}
    out = {"examples": data["examples"], "areas": areas}
    (SITE / "assets/zone-data.js").write_text("window.ZONES=" + json.dumps(out, separators=(",", ":")) + ";\n")
    print("zones.csv:", len(ood_every), "rows | indomain-zones.csv:", len(in_every), "rows")
    print("OOD d10 blended:", areas["blended"][10], "| In-domain d10 blended:", areas["indomain_blended"][10])


if __name__ == "__main__":
    main()
