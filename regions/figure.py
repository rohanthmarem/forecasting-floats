import json
from pathlib import Path

import numpy as np
import pandas as pd

from clouds import MONTHS, REPLAY, STORE
from measure import KEY, ROOT, pins
from methods import LEADS, areas_of, grade, outline, scores_of
from practice import contest_table
from shapes import Cloud, to_degrees, to_km

HOME = Path(__file__).resolve().parent
TURN = np.linspace(0, 2 * np.pi, 73)
RING = np.stack([np.cos(TURN), np.sin(TURN)])


def example(row_table, method, limits, title, note):
    first = row_table.iloc[0]
    with np.load(STORE / f"{first.date}.npz") as saved:
        cloud = saved["clouds"][saved["buoys"].tolist().index(first.buoy)].astype(float)
    home = first.stay_put_lat, first.stay_put_lon
    shapes = {"root": np.stack([Cloud(cloud[:, d // 2 - 1]).root for d in row_table.day])}
    table = row_table.assign(spread=[np.sqrt(np.linalg.det(r)) for r in shapes["root"]]).reset_index(drop=True)
    forms, inside = outline(method, table, shapes), scores_of(method, table, shapes) <= table.day.astype(str).map(limits)
    areas = areas_of(method, table, shapes, limits)
    source = REPLAY / "challenge" if first.date == "contest" else MONTHS / first.date / "input"
    past = pd.read_csv(source / "history.csv", dtype={"buoy": str})
    past = past[(past.buoy == first.buoy) & (past.epoch >= past.epoch.max() - 5 * 86400)].sort_values("epoch")
    local = lambda lat, lon: np.round(to_km(lat, lon, *home), 1).tolist()
    days = []
    for i, row in table.iterrows():
        pin = row[f"{method['pin']}_lat"], row[f"{method['pin']}_lon"]
        ring = to_degrees((limits[str(row.day)] * forms[i] @ RING).T, *pin)
        spots = cloud[::8, row.day // 2 - 1]
        days.append({"day": int(row.day), "zone": local(ring[:, 0], ring[:, 1]), "pin": local(*pin), "truth": local(row.truth_lat, row.truth_lon),
                     "opus": local(row.opus_lat, row.opus_lon), "astra": local(row.astra_lat, row.astra_lon),
                     "cloud": np.round(to_km(spots[:, 0], spots[:, 1], *home)).astype(int).tolist(), "inside": bool(inside[i]), "km2": round(float(areas[i]))})
    return {"title": title, "note": note, "past": local(past.latitude, past.longitude), "days": days}


def choose_examples(table, rows):
    whole = rows.groupby(["date", "buoy"]).filter(lambda g: len(g) == len(LEADS))
    last = whole[whole.day == 10]
    hits = last[last.set_index(["date", "buoy"]).index.isin(whole.groupby(["date", "buoy"]).inside.all().loc[lambda s: s].index)]
    misses = last[~last.inside]
    nearest = lambda pool, share: pool.iloc[(pool.km2 - pool.km2.quantile(share)).abs().argmin()]
    for found in (nearest(hits, 0.5), nearest(misses, 0.5)):
        yield table[(table.date == found.date) & (table.buoy == found.buoy)].sort_values("day"), found


def payload():
    plan, summary, contest = (json.loads((HOME / f"{name}.json").read_text()) for name in ("plan", "summary", "contest"))
    method, limits = plan["methods"]["pair_best"], plan["limits"]["pair_best"]["0.9"]
    ids = json.loads((REPLAY / "ids.json").read_text())
    spot = contest_table()
    spot = spot[spot.buoy == ids["SPOT-1249"]].sort_values("day")
    examples = [example(spot, method, contest["june_limits"]["pair_best"], "SPOT-1249", "2021 contest buoy, zone sized on June 2021")]
    table = pins(plan["test_dates"])
    rows = pd.read_csv(HOME / "second-year.csv", dtype={"buoy": str})
    names = ("Typical catch", "Typical miss")
    for name, (picked, found) in zip(names, choose_examples(table, rows[rows.method == "pair_best"])):
        examples.append(example(picked, method, limits, name, f"start {found.date}, buoy {found.buoy}"))
    return {"examples": examples, "summary": {name: targets["0.9"] for name, targets in summary.items()}}


def main():
    data = payload()
    page = (HOME / "figure.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    (HOME / "zones.html").write_text(page)
    print("zones.html", len(page), [(e["title"], e["note"], [d["inside"] for d in e["days"]], e["days"][-1]["km2"]) for e in data["examples"]])


if __name__ == "__main__":
    main()
