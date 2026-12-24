import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PLAN = json.loads((Path(__file__).resolve().parent / "plan.json").read_text())
LEADS = PLAN["leads_days"]
SCALE = dict(zip(LEADS, PLAN["scale_km"], strict=True))
WEIGHT = dict(zip(LEADS, PLAN["lead_weights"], strict=True))
CAP = PLAN["loss_cap"]
KEY = ["date", "buoy", "day"]
HOUR = 3600
DAY = 24 * HOUR
DARPA_BANDS_KM = [4, 8, 16, 32]
DARPA_POINTS = np.array([[5, 2, 1, 0, 0], [10, 4, 2, 0, 0], [25, 10, 5, 1, 0], [50, 20, 10, 2, 0], [100, 40, 20, 5, 0]])


def distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * PLAN["earth_radius_km"] * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def fix_at(times, lats, lons, target):
    i = int(np.searchsorted(times, target))
    if i < len(times) and times[i] == target:
        return float(lats[i]), float(lons[i])
    if i == 0 or i == len(times) or times[i] - times[i - 1] > PLAN["max_gap_hours"] * HOUR:
        return None
    share = (target - times[i - 1]) / (times[i] - times[i - 1])
    turn = (lons[i] - lons[i - 1] + 180) % 360 - 180
    return float(lats[i - 1] + share * (lats[i] - lats[i - 1])), float(lons[i - 1] + share * turn)


def describe_start(history, cutoff):
    rows = []
    for buoy, track in history.groupby("buoy"):
        track = track.sort_values("epoch")
        if track.epoch.iloc[-1] >= cutoff:
            raise ValueError("History reaches the cutoff")
        last = track.iloc[-1]
        recent = track[track.epoch >= cutoff - PLAN["mobility"]["window_hours"] * HOUR]
        offsets = distance(recent.latitude, recent.longitude, last.latitude, last.longitude)
        rows.append((buoy, last.latitude, last.longitude, float(np.quantile(offsets, PLAN["mobility"]["quantile"]))))
    return pd.DataFrame(rows, columns=["buoy", "start_lat", "start_lon", "mobility_km"])


def locate_truth(reports, cutoff):
    rows = []
    for buoy, track in reports.groupby("buoy"):
        track = track.sort_values("epoch")
        times, lats, lons = (track[c].to_numpy() for c in ("epoch", "latitude", "longitude"))
        for day in LEADS:
            fix = fix_at(times, lats, lons, cutoff + day * DAY)
            if fix:
                rows.append((buoy, day, *fix))
    return pd.DataFrame(rows, columns=["buoy", "day", "truth_lat", "truth_lon"])


def build_grid(cohort, truth):
    grid = cohort.merge(pd.DataFrame({"day": LEADS}), how="cross").merge(truth, on=KEY, how="left", validate="one_to_one")
    grid["scored"] = grid.truth_lat.notna()
    grid["moving"] = grid.mobility_km > PLAN["mobility"]["stationary_km"]
    grid["mobility"] = np.digitize(grid.mobility_km, PLAN["mobility"]["edges_km"], right=True)
    grid["scale"] = grid.day.map(SCALE)
    grid["weight"] = grid.day.map(WEIGHT)
    grid["displacement_km"] = distance(grid.start_lat, grid.start_lon, grid.truth_lat, grid.truth_lon)
    return grid.sort_values(KEY).reset_index(drop=True)


def usable(frame):
    lat, lon = (pd.to_numeric(frame[c], errors="coerce") for c in ("latitude", "longitude"))
    return np.isfinite(lat) & np.isfinite(lon) & lat.abs().le(90) & lon.abs().le(360)


def attach_points(grid, forecast):
    forecast = forecast[usable(forecast) & ~forecast.duplicated(KEY, keep=False)]
    forecast = forecast.astype({"latitude": float, "longitude": float})
    table = grid.merge(forecast[KEY + ["latitude", "longitude"]], on=KEY, how="left", validate="one_to_one")
    table["imputed"] = table.latitude.isna()
    table["latitude"] = table.latitude.fillna(table.start_lat)
    table["longitude"] = table.longitude.fillna(table.start_lon)
    table["km"] = distance(table.latitude, table.longitude, table.truth_lat, table.truth_lon)
    table["loss"] = np.minimum(table.km / table.scale, CAP)
    table["reach_km"] = distance(table.latitude, table.longitude, table.start_lat, table.start_lon)
    return table


def weighted_by_date(table, column="loss"):
    table = table[table.scored]
    total = (table[column] * table.weight).groupby(table.date).sum()
    return total / table.weight.groupby(table.date).sum()


def skill(table, still, column="loss"):
    return 100 * (1 - weighted_by_date(table, column).mean() / weighted_by_date(still, column).mean())


def darpa_points(table):
    errors = table.assign(km=table.km.where(table.scored)).pivot(index=["date", "buoy"], columns="day", values="km")
    errors = errors[LEADS].to_numpy()
    seen = np.logical_and.accumulate(~np.isnan(errors), axis=1)
    alive = np.logical_and.accumulate(np.nan_to_num(errors, nan=0) <= 32, axis=1)
    bands = np.searchsorted(DARPA_BANDS_KM, np.nan_to_num(errors, nan=1e6), side="right")
    return int((DARPA_POINTS[np.arange(len(LEADS)), bands] * seen * alive).sum())


def skill_matrix(table, still):
    names = ["slow", "medium", "fast"]
    matrix = pd.DataFrame(index=names + ["all"], columns=LEADS, dtype=float)
    for row, name in enumerate(matrix.index):
        for day in LEADS:
            keep = (table.day == day) & table.scored & ((name == "all") | (table.mobility == row))
            if keep.any():
                matrix.loc[name, day] = skill(table[keep], still[keep])
    return matrix.round(1)


def summarize(table, still):
    moving, rest = table[table.moving], still[still.moving]
    scored = moving[moving.scored]
    parked = table[~table.moving & table.scored]
    by_lead = scored.groupby("day").agg(median_km=("km", "median"), mean_km=("km", "mean"),
                                        p90_km=("km", lambda v: v.quantile(.9)),
                                        capped=("loss", lambda v: float((v >= CAP).mean())))
    ratio = scored.reach_km / scored.displacement_km.clip(lower=.5)
    by_lead["displacement_ratio"] = ratio.groupby(scored.day).median()
    for km in DARPA_BANDS_KM:
        by_lead[f"within_{km}km"] = scored.km.lt(km).groupby(scored.day).mean()
    flat = lambda t: float(np.average(t.loss[t.scored], weights=t.weight[t.scored]))
    return {
        "skill": float(skill(moving, rest)),
        "loss": float(weighted_by_date(moving).mean()),
        "skill_uncapped_km": float(skill(moving.assign(ratio=moving.km / moving.scale), rest.assign(ratio=rest.km / rest.scale), "ratio")),
        "skill_all_buoys": float(skill(table, still)),
        "skill_pooled_tracks": 100 * (1 - flat(moving) / flat(rest)),
        "stationary_mean_km": float(parked.km.mean()) if len(parked) else None,
        "darpa_points_2021_rules": darpa_points(table),
        "scored_checkpoints": int(len(scored)),
        "imputed_rows": int(table.imputed.sum()),
        "matrix": skill_matrix(moving, rest).to_dict("index"),
        "by_lead": by_lead.round(3).to_dict("index"),
    }


def sign_flip_p(delta):
    delta = np.asarray(delta, dtype=float)
    halves = np.array_split(delta, 2)
    sums = [np.array([0.0]) for _ in halves]
    for side, half in enumerate(halves):
        for value in half:
            sums[side] = np.concatenate([sums[side] + value, sums[side] - value])
    left, right = sums[0], np.sort(sums[1])
    edge = abs(delta.sum()) - 1e-9
    above = len(right) - np.searchsorted(right, edge - left, side="left")
    below = np.searchsorted(right, -edge - left, side="right")
    return float(min(1, (above.sum() + below.sum()) / 2 ** len(delta)))


def judge(low, high, p):
    margin = PLAN["decision"]["practical_skill_points"]
    clear = (low > 0 or high < 0) and p < 1 - PLAN["decision"]["confidence"]
    if -margin < low and high < margin:
        return "practically equal"
    if not clear:
        return "no detectable difference"
    return "first wins" if low > 0 else "second wins"


def compare(first, second, still):
    first, second, still = (t[t.moving].reset_index(drop=True) for t in (first, second, still))
    still_loss = float(weighted_by_date(still).mean())
    delta = weighted_by_date(second) - weighted_by_date(first)
    lead = 100 * delta / still_loss
    middle, spread = float(lead.mean()), float(lead.std(ddof=1) / np.sqrt(len(lead)))
    reach = stats.t.ppf(.5 + PLAN["decision"]["confidence"] / 2, len(lead) - 1) * spread
    p = sign_flip_p(lead)
    return {
        "skill_lead": middle,
        "interval": [middle - reach, middle + reach],
        "sign_flip_p": p,
        "dates_won": int((lead > 0).sum()),
        "dates": len(lead),
        "verdict": judge(middle - reach, middle + reach, p),
    }


def compare_builds(first_losses, second_losses):
    pool = np.array([*first_losses, *second_losses], dtype=float)
    size = len(first_losses)
    observed = abs(pool[:size].mean() - pool[size:].mean())
    splits = [abs(pool[list(c)].mean() - np.delete(pool, c).mean()) for c in combinations(range(len(pool)), size)]
    return float(np.mean(np.array(splits) >= observed - 1e-12))


def energy(table, members):
    count = PLAN["ensemble_members"]
    keyed = members[usable(members)].astype({"latitude": float, "longitude": float})
    keyed = keyed.sort_values(KEY + ["member"])
    sizes = keyed.groupby(KEY).member.agg(["size", "nunique"])
    complete = sizes[(sizes["size"] == count) & (sizes["nunique"] == count)].index
    rows = table[table.scored & table.moving].set_index(KEY)
    whole = rows.index.isin(complete)
    lat, lon = (np.repeat(rows[c].to_numpy()[:, None], count, axis=1) for c in ("latitude", "longitude"))
    keyed = keyed.set_index(KEY)
    keyed = keyed[keyed.index.isin(rows.index[whole])].sort_index(kind="stable")
    order = rows.index[whole].argsort()
    for grid, column in ((lat, "latitude"), (lon, "longitude")):
        grid[np.flatnonzero(whole)[order]] = keyed[column].to_numpy().reshape(-1, count)
    miss = distance(lat, lon, rows.truth_lat.to_numpy()[:, None], rows.truth_lon.to_numpy()[:, None])
    spread = np.concatenate([distance(lat[i:i + 500, :, None], lon[i:i + 500, :, None], lat[i:i + 500, None], lon[i:i + 500, None]).sum((1, 2))
                             for i in range(0, len(rows), 500)])
    rows["energy"] = (miss.mean(1) - spread / (2 * count * (count - 1))) / rows.scale
    rows["still"] = rows.displacement_km / rows.scale
    turn = (lon - lon[:, :1] + 180) % 360 - 180
    mid_lat, mid_lon = lat.mean(1), lon[:, 0] + turn.mean(1)
    radius = distance(lat, lon, mid_lat[:, None], mid_lon[:, None])
    truth_radius = distance(rows.truth_lat, rows.truth_lon, mid_lat, mid_lon)
    rows = rows.reset_index()
    return {
        "point_filled_checkpoints": int((~whole).sum()),
        "energy_skill": float(100 * (1 - weighted_by_date(rows, "energy").mean() / weighted_by_date(rows, "still").mean())),
        "coverage_50": float((truth_radius <= np.quantile(radius, .5, axis=1)).mean()),
        "coverage_90": float((truth_radius <= np.quantile(radius, .9, axis=1)).mean()),
    }


def read_entry(folder, dates, name):
    columns = ["buoy", "day", *(["member"] if name == "ensemble.csv" else []), "latitude", "longitude"]
    frames = [pd.DataFrame(columns=["date", *columns])]
    for date in dates:
        try:
            frame = pd.read_csv(Path(folder) / date / name, dtype=str)
        except (FileNotFoundError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        frame = frame.reindex(columns=columns).assign(date=date)
        frame[columns[1:]] = frame[columns[1:]].apply(pd.to_numeric, errors="coerce")
        frames.append(frame.dropna())
    table = pd.concat(frames, ignore_index=True)
    return table.astype({column: float for column in columns[1:]})


def evaluate(cohort, truth, entries, ensembles=None):
    grid = build_grid(cohort, truth)
    still = attach_points(grid, pd.DataFrame(columns=KEY + ["latitude", "longitude"]))
    tables = {name: attach_points(grid, forecast) for name, forecast in entries.items()}
    result = {"entries": {name: summarize(table, still) for name, table in tables.items()}, "deciding": {}, "context": {}, "builds": {}}
    for first, second in combinations(tables, 2):
        sides = {first.split("-")[0], second.split("-")[0]}
        place = "deciding" if sides == set(PLAN["models"]) else "context"
        result[place][f"{first} vs {second}"] = compare(tables[first], tables[second], still)
    for name, members in (ensembles or {}).items():
        result["entries"][name]["ensemble"] = energy(tables[name], members)
    groups = {m: [v["loss"] for k, v in result["entries"].items() if k.split("-")[0] == m] for m in PLAN["models"]}
    for first, second in combinations(groups, 2):
        if min(len(groups[first]), len(groups[second])) >= 3:
            result["builds"][f"{first} vs {second}"] = compare_builds(groups[first], groups[second])
    return result, tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("entries", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    cohort, truth = (pd.read_csv(p, dtype={"buoy": str}) for p in (options.cohort, options.truth))
    dates = sorted(cohort.date.unique())
    names = sorted(p.name for p in options.entries.iterdir() if p.is_dir())
    points = {n: read_entry(options.entries / n, dates, "point.csv") for n in names}
    ensembles = {n: read_entry(options.entries / n, dates, "ensemble.csv") for n in names if n not in PLAN["references"]}
    result, tables = evaluate(cohort, truth, points, ensembles)
    options.out.mkdir(parents=True, exist_ok=True)
    (options.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.concat([t.assign(entry=n) for n, t in tables.items()]).to_csv(options.out / "checkpoints.csv", index=False)
    print(pd.DataFrame({n: {k: v[k] for k in ("skill", "loss", "imputed_rows", "darpa_points_2021_rules")} for n, v in result["entries"].items()}).T.round(3).to_string())
    print(json.dumps(result["deciding"], indent=1))


if __name__ == "__main__":
    main()
