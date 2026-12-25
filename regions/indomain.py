import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from scipy.stats import chi2

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path[:0] = [str(HOME), str(ROOT)]

from measure import YEARS
from methods import LEADS, SPEEDS, bar, by_day, groups_of
from shapes import middle_of, to_km

H2H = ROOT / "headtohead"
ENTRIES = H2H / "store/test/entries"
SEAL = H2H / "record/forecasts.sha256"
PINS = ("opus1", "astra1", "pair1", "straight_line", "stay_put")
POWERS = (0.0, 0.25, 0.5, 0.75, 1.0)
TARGETS = (0.5, 0.8, 0.9, 0.95)
KEY = ["date", "buoy", "day"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_seal():
    lines = SEAL.read_text().splitlines()
    checks = {name: h for h, name in (line.split("  ") for line in lines)}
    assert digest(H2H / "store/test/cohort.csv") == checks["cohort.csv"]
    for model in ("astra-1", "opus-1", "persistence", "velocity"):
        for date in YEARS["first"] + YEARS["second"]:
            for fname in ("point.csv", "ensemble.csv"):
                rel = f"entries/{model}/{date}/{fname}"
                if rel in checks:
                    assert digest(H2H / "store/test" / rel) == checks[rel], rel


def load_name_map():
    out = {}
    for p in sorted((H2H / "private/names").glob("*.csv")):
        for r in pd.read_csv(p, dtype=str).itertuples():
            out[(p.stem, r.buoy)] = r.platform_code
    return out


def load_data(dates):
    h2h_chk = pd.read_csv(H2H / "record/result/checkpoints.csv", dtype={"buoy": str})
    sub = h2h_chk[h2h_chk.date.isin(dates) & h2h_chk.moving & h2h_chk.scored]
    piv = sub.set_index(KEY + ["mobility_km", "start_lat", "start_lon", "truth_lat", "truth_lon", "entry"])[["latitude", "longitude"]].unstack()
    mapping = {"opus1": "opus-1", "astra1": "astra-1", "straight_line": "velocity", "stay_put": "persistence"}
    places = {k: piv.xs(v, axis=1, level="entry").to_numpy() for k, v in mapping.items()}
    places["pair1"] = middle_of(places["opus1"], places["astra1"])
    table = piv.index.to_frame(index=False)
    for pin, place in places.items():
        offset = to_km(table.truth_lat, table.truth_lon, *place.T)
        table = table.assign(**{f"{pin}_lat": place[:, 0], f"{pin}_lon": place[:, 1], f"{pin}_east": offset[:, 0], f"{pin}_north": offset[:, 1]})
    table = table.sort_values(KEY).reset_index(drop=True)

    # Load 50-member ensembles for opus-1 and astra-1 and compute Lambert equal-area covariances
    roots = {src: np.full((len(table), 2, 2), np.nan) for src in ("opus1", "astra1", "both")}
    means = {src: np.full((len(table), 2), np.nan) for src in ("opus1", "astra1", "both")}
    raw_in = {src: np.zeros(len(table), dtype=bool) for src in ("opus1", "astra1", "both")}
    raw_km2 = {src: np.full(len(table), np.nan) for src in ("opus1", "astra1", "both")}
    raw_circle_in = {src: np.zeros(len(table), dtype=bool) for src in ("opus1", "astra1", "both")}
    raw_circle_km2 = {src: np.full(len(table), np.nan) for src in ("opus1", "astra1", "both")}
    chi2_90 = float(chi2.ppf(0.9, 2))

    for date, g in table.groupby("date", sort=False):
        ens = {}
        for src, folder in (("opus1", "opus-1"), ("astra1", "astra-1")):
            df = pd.read_csv(ENTRIES / folder / date / "ensemble.csv", dtype={"buoy": str})
            df = df.sort_values(["buoy", "day", "member"])
            ens[src] = {k: part[["latitude", "longitude"]].to_numpy() for k, part in df.groupby(["buoy", "day"], sort=False)}
        for idx, row in zip(g.index, g.itertuples()):
            k = (row.buoy, row.day)
            pts_by = {"opus1": ens["opus1"][k], "astra1": ens["astra1"][k]}
            pts_by["both"] = np.concatenate([pts_by["opus1"], pts_by["astra1"]], axis=0)
            for src, places_m in pts_by.items():
                lat0, lon0 = np.median(places_m, axis=0)
                xy = to_km(places_m[:, 0], places_m[:, 1], lat0, lon0)
                mu = xy.mean(0)
                cov = np.cov(xy.T) + 1e-6 * np.eye(2)
                L = np.linalg.cholesky(cov)
                roots[src][idx] = L
                means[src][idx] = mu
                truth_xy = to_km(row.truth_lat, row.truth_lon, lat0, lon0) - mu
                # Uncalibrated 90% Gaussian/Mahalanobis ellipse with finite-sample predictive factor (1 + 1/N)
                n_m = len(places_m)
                pred_cov = cov * (1.0 + 1.0 / n_m)
                d2 = float(truth_xy @ np.linalg.solve(pred_cov, truth_xy))
                raw_in[src][idx] = d2 <= chi2_90
                raw_km2[src][idx] = float(np.pi * chi2_90 * np.sqrt(np.linalg.det(pred_cov)))
                # Uncalibrated 90% empirical circle (90th percentile radius from ensemble mean)
                radii = np.hypot(xy[:, 0] - mu[0], xy[:, 1] - mu[1])
                r90 = float(np.quantile(radii, 0.9))
                raw_circle_in[src][idx] = float(np.hypot(truth_xy[0], truth_xy[1])) <= r90
                raw_circle_km2[src][idx] = float(np.pi * r90 ** 2)

    for src in ("opus1", "astra1", "both"):
        table[f"spread_{src}"] = np.sqrt(roots[src][:, 0, 0] * roots[src][:, 1, 1])
    shapes = {"roots": roots, "raw_in": raw_in, "raw_km2": raw_km2, "raw_circle_in": raw_circle_in, "raw_circle_km2": raw_circle_km2}
    return table, shapes


def candidates():
    for pin, power in product(PINS, POWERS):
        yield {"kind": "circle", "pin": pin, "by": "movement", "power": power}
    for pin, src in (("opus1", "opus1"), ("astra1", "astra1"), ("pair1", "opus1"), ("pair1", "astra1"), ("pair1", "both")):
        for kind, power in product(("circle", "ellipse"), POWERS[1:]):
            yield {"kind": kind, "pin": pin, "by": src, "power": power}


def even_candidates():
    for m in candidates():
        if m["pin"] == "pair1":
            yield m | {"even": True}


def label(m):
    return " ".join(str(v) for v in m.values())


def outline(m, table, shapes, default_spreads):
    circle = np.broadcast_to(np.eye(2), (len(table), 2, 2))
    by = m["by"]
    if by == "movement":
        return circle * (table.mobility_km.clip(lower=1).to_numpy() ** m["power"])[:, None, None]
    root = shapes["roots"][by]
    fallback = circle * float(default_spreads[by])
    root = np.where(np.isnan(root), fallback, root)
    if m["kind"] == "circle":
        return circle * (np.sqrt(np.linalg.det(root)) ** m["power"])[:, None, None]
    sizes, axes = np.linalg.eigh(root @ root.transpose(0, 2, 1))
    return axes * sizes[:, None, :] ** (m["power"] / 2)


def scores_of(m, table, shapes, default_spreads):
    offset = table[[f"{m['pin']}_east", f"{m['pin']}_north"]].to_numpy()
    return np.linalg.norm(np.linalg.solve(outline(m, table, shapes, default_spreads), offset[..., None])[..., 0], axis=1)


def areas_of(m, table, shapes, limits, default_spreads):
    limit = groups_of(m, table).map(limits).to_numpy()
    return np.pi * limit ** 2 * np.abs(np.linalg.det(outline(m, table, shapes, default_spreads)))


def limits_for(m, scores, table, target):
    return pd.Series(scores).groupby(groups_of(m, table).to_numpy()).apply(bar, target).to_dict()


def grade_one(m, table, shapes, limits, default_spreads):
    scores = scores_of(m, table, shapes, default_spreads)
    speed = np.array(SPEEDS)[np.digitize(table.mobility_km, [29, 50], right=True)]
    return pd.DataFrame({
        "date": table.date, "buoy": table.buoy, "day": table.day,
        "mobility_km": table.mobility_km, "speed": speed,
        "start_lat": table.start_lat, "start_lon": table.start_lon,
        "inside": scores <= groups_of(m, table).map(limits).to_numpy(),
        "km2": areas_of(m, table, shapes, limits, default_spreads),
    })


def held_out(m, table, shapes, target=0.9):
    parts = []
    for date in table.date.unique():
        rest = (table.date != date).to_numpy()
        tr = table[rest]
        defs = {src: float(tr[f"spread_{src}"].median()) for src in ("opus1", "astra1", "both")}
        sc_tr = scores_of(m, tr, {"roots": {k: v[rest] for k, v in shapes["roots"].items()}}, defs)
        lim = limits_for(m, sc_tr, tr, target)
        te = table[~rest]
        parts.append(grade_one(m, te, {"roots": {k: v[~rest] for k, v in shapes["roots"].items()}}, lim, defs))
    return pd.concat(parts, ignore_index=True)


def date_equal_series(rows, column):
    # Average within (date, day) first, then equally across days for each date — matches by_day(rows).mean()!
    return rows.groupby(["date", "day"])[column].mean().groupby("date").mean().sort_index().to_numpy()


def bootstrap_ci(arr, block=1, draws=4000):
    rng = np.random.default_rng(0)
    n = len(arr)
    if block <= 1:
        picks = rng.integers(0, n, (draws, n))
        means = arr[picks].mean(1)
    else:
        blocks = np.array([arr[i:i + block] for i in range(n - block + 1)])
        k = int(np.ceil(n / block))
        picks = rng.integers(0, len(blocks), (draws, k))
        means = blocks[picks].reshape(draws, -1)[:, :n].mean(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize(rows, y1_real, name_map):
    rows = rows.copy()
    rows["real_buoy"] = [name_map.get((d, b)) for d, b in zip(rows.date, rows.buoy)]
    rows["novelty"] = np.where(rows.real_buoy.isin(y1_real), "repeat_Y1", "new_Y2")
    rows["month"] = pd.to_datetime(rows.date).dt.month
    rows["season"] = np.where(rows.month.isin([12, 1, 2]), "DJF",
                              np.where(rows.month.isin([3, 4, 5]), "MAM",
                                       np.where(rows.month.isin([6, 7, 8]), "JJA", "SON")))
    rows["lat_band"] = pd.cut(rows.start_lat, [19, 30, 38, 53], labels=["20-30N", "30-38N", "38-52N"]).astype(str)

    days = {}
    for day in LEADS:
        part = rows[rows.day == day]
        d_cov = part.groupby("date").inside.mean().sort_index().to_numpy()
        d_km2 = part.groupby("date").km2.mean().sort_index().to_numpy()
        days[day] = {
            "coverage": float(d_cov.mean()),
            "coverage_interval": bootstrap_ci(d_cov, 1),
            "coverage_block3": bootstrap_ci(d_cov, 3),
            "mean_km2": float(d_km2.mean()),
            "mean_interval": bootstrap_ci(d_km2, 1),
            "median_km2": float(part.km2.median()),
            "radius_km": float(np.sqrt(part.km2.median() / np.pi)),
        }
    overall_dates = date_equal_series(rows, "inside")
    speeds = {}
    for sp, part in rows.groupby("speed"):
        arr = part.groupby("date").inside.mean().sort_index().to_numpy()
        speeds[sp] = {"coverage": float(arr.mean()), "pooled": float(part.inside.mean()), "interval": bootstrap_ci(arr, 1), "block3": bootstrap_ci(arr, 3)}
    novelty = {}
    for nv, part in rows.groupby("novelty"):
        novelty[nv] = {"coverage": float(part.inside.mean()), "n": int(len(part)),
                       "fast_coverage": float(part[part.speed == "fast"].inside.mean()),
                       "fast_n": int((part.speed == "fast").sum())}
    seasons = {s: {"coverage": float(p.inside.mean()), "n": int(len(p))} for s, p in rows.groupby("season")}
    lat_bands = {lb: {"coverage": float(p.inside.mean()), "n": int(len(p)), "d10_km2": float(p[p.day == 10].km2.mean())} for lb, p in rows.groupby("lat_band")}
    return {
        "days": days, "speeds": speeds, "novelty": novelty, "seasons": seasons, "lat_bands": lat_bands,
        "coverage": float(overall_dates.mean()),
        "coverage_pooled": float(rows.inside.mean()),
        "coverage_interval": bootstrap_ci(overall_dates, 1),
        "coverage_block3": bootstrap_ci(overall_dates, 3),
    }


def oracle_d10(m, t2, s2, defs):
    sc = scores_of(m, t2, s2, defs)
    d10 = (t2.day == 10).to_numpy()
    det = np.abs(np.linalg.det(outline(m, t2, s2, defs)))
    if m.get("even"):
        sp = np.array(SPEEDS)[np.digitize(t2.mobility_km, [29, 50], right=True)]
        areas = []
        for s in SPEEDS:
            mask = d10 & (sp == s)
            q90 = np.quantile(sc[mask], 0.90)
            areas.extend(np.pi * q90 ** 2 * det[mask])
        return float(np.mean(areas))
    q90 = np.quantile(sc[d10], 0.90)
    return float(np.mean(np.pi * q90 ** 2 * det[d10]))


def independent_verify(plan, t2, saved_rows):
    method = plan["methods"]["pair1_best"]
    limits = plan["limits"]["pair1_best"]["0.9"]
    EARTH_KM = 6371.0088

    def bearing_offset(lat0, lon0, lat, lon):
        a, b, turn = np.radians(lat0), np.radians(lat), np.radians(lon - lon0)
        gap = 2 * EARTH_KM * np.arcsin(np.sqrt(np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(turn / 2) ** 2))
        heading = np.arctan2(np.sin(turn) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(turn))
        return np.array([gap * np.sin(heading), gap * np.cos(heading)])

    def cylinder(lat, lon, lat0, lon0):
        shrink = np.cos(np.radians(lat0))
        return np.stack([EARTH_KM * np.radians(np.asarray(lon) - lon0) * shrink,
                         EARTH_KM * (np.sin(np.radians(lat)) - np.sin(np.radians(lat0))) / shrink])

    recomputed = []
    for date, g in t2.groupby("date", sort=False):
        ens = {}
        for src, folder in (("opus1", "opus-1"), ("astra1", "astra-1")):
            df = pd.read_csv(ENTRIES / folder / date / "ensemble.csv", dtype={"buoy": str})
            ens[src] = {k: part[["latitude", "longitude"]].to_numpy() for k, part in df.groupby(["buoy", "day"], sort=False)}
        for r in g.itertuples():
            k = (r.buoy, r.day)
            cloud = np.concatenate([ens["opus1"][k], ens["astra1"][k]], axis=0) if method["by"] == "both" else ens[method["by"]][k]
            lat0, lon0 = cloud.mean(0)
            pts = cylinder(cloud[:, 0], cloud[:, 1], lat0, lon0)
            shape = fractional_matrix_power(np.cov(pts), method["power"])
            pin = ((r.opus1_lat + r.astra1_lat) / 2, (r.opus1_lon + r.astra1_lon) / 2)
            off = bearing_offset(*pin, r.truth_lat, r.truth_lon)
            lim = limits[str(r.day)]
            inside = bool(off @ np.linalg.solve(shape, off) <= lim ** 2)
            km2 = float(np.pi * lim ** 2 * np.sqrt(np.linalg.det(shape)))
            recomputed.append((date, r.buoy, r.day, inside, km2))
    again = pd.DataFrame(recomputed, columns=["date", "buoy", "day", "rec_in", "rec_km2"])
    chk = saved_rows.merge(again, on=["date", "buoy", "day"], validate="one_to_one")
    ratio = chk.rec_km2 / chk.km2
    return {
        "n": int(len(chk)),
        "agreement": float((chk.inside == chk.rec_in).mean()),
        "saved_cov": float(chk.inside.mean()),
        "recomputed_cov": float(chk.rec_in.mean()),
        "area_ratio_median": float(ratio.median()),
        "area_ratio_p05_p95": [float(ratio.quantile(0.05)), float(ratio.quantile(0.95))],
    }


def main():
    verify_seal()
    print("Head-to-head forecast seal verified.")
    t1, s1 = load_data(YEARS["first"])
    t2, s2 = load_data(YEARS["second"])
    print(f"Loaded Y1={len(t1)} checkpoints, Y2={len(t2)} checkpoints (0 missing ensembles).")

    # 1. Year-1 LOO CV selection (strictly on Year 1, zero peeking at Year 2)
    rows = []
    for m in list(candidates()) + list(even_candidates()):
        out = held_out(m, t1, s1)
        res, sp = by_day(out), out.groupby("speed").inside.mean()
        rows.append({
            "method": label(m), "spec": m, "coverage": res.coverage.mean(),
            "typical_km2": float(np.exp(np.log(res.km2).mean())),
            **{f"day{d}": res.km2[d] for d in LEADS}, **sp[list(SPEEDS)],
        })
    ranking = pd.DataFrame(rows).sort_values("typical_km2").reset_index(drop=True)
    ranking.drop(columns="spec").to_csv(HOME / "indomain-first-year.csv", index=False)
    print("\nTop 15 in-domain Year-1 LOO CV candidates:")
    print(ranking.drop(columns="spec").head(15).round(3).to_string())

    pick = lambda df, pred: next(s for s in df.spec if pred(s))
    shared = ranking[[not s.get("even") for s in ranking.spec]]
    chosen = {f"{pin}_circle": pick(shared, lambda s, p=pin: s["kind"] == "circle" and s["pin"] == p and s["power"] == 0) for pin in PINS}
    chosen |= {f"{pin}_best": pick(shared, lambda s, p=pin: s["pin"] == p) for pin in PINS}
    chosen["pair1_spread_circle"] = pick(shared, lambda s: s["pin"] == "pair1" and s["kind"] == "circle" and s["by"] != "movement")
    chosen["pair1_even"] = pick(ranking, lambda s: s.get("even"))

    default_spreads = {src: float(t1[f"spread_{src}"].median()) for src in ("opus1", "astra1", "both")}
    limits = {name: {str(t): limits_for(m, scores_of(m, t1, s1, default_spreads), t1, t) for t in TARGETS} for name, m in chosen.items()}
    plan = {
        "calibration_dates": YEARS["first"],
        "test_dates": YEARS["second"],
        "headtohead_seal_sha256": digest(SEAL),
        "default_spreads": default_spreads,
        "methods": chosen,
        "limits": limits,
        "code": {"indomain.py": digest(HOME / "indomain.py"), "shapes.py": digest(HOME / "shapes.py"), "methods.py": digest(HOME / "methods.py")},
    }
    (HOME / "indomain-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("\nLocked indomain-plan.json:", digest(HOME / "indomain-plan.json"))
    print("Selected winners:")
    for k in ("pair1_best", "pair1_even", "pair1_spread_circle", "opus1_best", "astra1_best"):
        print(f"  {k:<20}: {chosen[k]}")

    # 2. Grade ONCE on Year 2
    name_map = load_name_map()
    y1_real = {name_map.get((d, b)) for d, b in zip(t1.date, t1.buoy)}
    summary, kept = {}, []
    for name, m in chosen.items():
        for target_str, lim in limits[name].items():
            res_rows = grade_one(m, t2, s2, lim, default_spreads)
            summary.setdefault(name, {})[target_str] = summarize(res_rows, y1_real, name_map)
            if target_str == "0.9":
                summary[name][target_str]["oracle_d10_km2"] = oracle_d10(m, t2, s2, default_spreads)
                kept.append(res_rows.assign(method=name))

    # Also add uncalibrated 90% empirical ellipses & circles for opus1, astra1, both!
    speed2 = np.array(SPEEDS)[np.digitize(t2.mobility_km, [29, 50], right=True)]
    for src in ("opus1", "astra1", "both"):
        for suffix, in_key, km2_key in (("uncorrected_ellipse", "raw_in", "raw_km2"), ("uncorrected_circle", "raw_circle_in", "raw_circle_km2")):
            name = f"{src}_{suffix}"
            df_raw = pd.DataFrame({
                "date": t2.date, "buoy": t2.buoy, "day": t2.day, "mobility_km": t2.mobility_km, "speed": speed2,
                "start_lat": t2.start_lat, "start_lon": t2.start_lon,
                "inside": s2[in_key][src], "km2": s2[km2_key][src],
            })
            summary.setdefault(name, {})["0.9"] = summarize(df_raw, y1_real, name_map)
            kept.append(df_raw.assign(method=name))

    # 3. Reversed-halves check (calibrate on Y2, test on Y1)
    defs2 = {src: float(t2[f"spread_{src}"].median()) for src in ("opus1", "astra1", "both")}
    swapped = {}
    for name in ("pair1_best", "pair1_even", "opus1_best", "astra1_best", "opus1_circle", "astra1_circle", "pair1_circle"):
        m = chosen[name]
        lim2 = limits_for(m, scores_of(m, t2, s2, defs2), t2, 0.9)
        g1 = grade_one(m, t1, s1, lim2, defs2)
        swapped[name] = {"coverage": float(date_equal_series(g1, "inside").mean()), "d10_km2": float(g1[g1.day == 10].groupby("date").km2.mean().mean())}

    # 4. Independent verification of pair1_best
    saved_df = pd.concat(kept, ignore_index=True)
    verify_res = independent_verify(plan, t2, saved_df[saved_df.method == "pair1_best"])
    summary["_meta"] = {"swapped_Y2_to_Y1": swapped, "independent_verify": verify_res}

    saved_df.drop(columns=["start_lat", "start_lon"]).to_csv(HOME / "indomain-second-year.csv", index=False, float_format="%.6g")
    (HOME / "indomain-summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    print("\n=== IN-DOMAIN YEAR-2 RESULTS (TARGET 0.9) ===")
    print(f"{'method':<26} {'cov':>6} {'block3_CI':>15} {'d2_km2':>7} {'d10_km2':>8} {'d10_cov':>7} {'oracle90':>9} {'slow':>6} {'med':>6} {'fast':>6} {'repY1':>6} {'newY2':>6} {'newFast':>7}")
    for name in list(chosen) + ["opus1_uncorrected_ellipse", "astra1_uncorrected_ellipse", "both_uncorrected_ellipse", "both_uncorrected_circle"]:
        x = summary[name]["0.9"]
        ci = f"[{x['coverage_block3'][0]:.3f},{x['coverage_block3'][1]:.3f}]"
        orc = f"{x.get('oracle_d10_km2', float('nan')):9.0f}" if "oracle_d10_km2" in x else f"{'—':>9}"
        print(f"{name:<26} {x['coverage']:6.3f} {ci:>15} {x['days'][2]['mean_km2']:7.0f} {x['days'][10]['mean_km2']:8.0f} "
              f"{x['days'][10]['coverage']:7.3f} {orc} {x['speeds']['slow']['coverage']:6.3f} {x['speeds']['medium']['coverage']:6.3f} {x['speeds']['fast']['coverage']:6.3f} "
              f"{x['novelty']['repeat_Y1']['coverage']:6.3f} {x['novelty']['new_Y2']['coverage']:6.3f} {x['novelty']['new_Y2']['fast_coverage']:7.3f}")
    print("\nSwapped halves (Y2->Y1):", json.dumps(swapped, indent=2))
    print("Independent verification:", json.dumps(verify_res, indent=2))


if __name__ == "__main__":
    main()
