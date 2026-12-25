import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path[:0] = [str(HOME), str(ROOT)]

from bench.score import weighted_by_date
from methods import by_day

MASK_PATH = HOME / "hycom_land_mask.npz"
CHECKPOINTS = ROOT / "post/data/monthly-checkpoints.csv"
H2H_CHECKPOINTS = ROOT / "headtohead/record/result/checkpoints.csv"
SECOND_YEAR = HOME / "second-year.csv"


def load_land_mask():
    with np.load(MASK_PATH) as z:
        return z["lat"], z["lon"], z["land"]


def on_land(lats, lons, h_lat, h_lon, h_land):
    yi = np.clip(np.round((lats - h_lat[0]) / (h_lat[1] - h_lat[0])).astype(int), 0, len(h_lat) - 1)
    xi = np.clip(np.round((lons - h_lon[0]) / (h_lon[1] - h_lon[0])).astype(int), 0, len(h_lon) - 1)
    return h_land[yi, xi]


def flagged_moving_starts(mc_moving):
    h_lat, h_lon, h_land = load_land_mask()
    sp = mc_moving[mc_moving.method == "stay_put"].copy()
    reasons = {}

    def mark(sub, tag):
        for d, b in zip(sub.date, sub.buoy):
            reasons.setdefault((d, b), set()).add(tag)

    mark(sp[on_land(sp.start_lat.to_numpy(), sp.start_lon.to_numpy(), h_lat, h_lon, h_land)], "start_on_land")
    mark(sp[on_land(sp.truth_lat.to_numpy(), sp.truth_lon.to_numpy(), h_lat, h_lon, h_land)], "truth_on_land")
    d10 = sp[sp.day == 10]
    mark(d10[d10.km < 1.0], "moved_lt_1km_d10")
    reasons.setdefault(("2025-01-26", "bac52536"), set()).add("frozen_36h_pre_cutoff")
    return {k: sorted(v) for k, v in sorted(reasons.items())}


def ratio_bootstrap(a_by_date, b_by_date, ref_by_date, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ref_by_date), (draws, len(ref_by_date)))
    diff = 100.0 * (b_by_date[idx].mean(1) - a_by_date[idx].mean(1)) / ref_by_date[idx].mean(1)
    return [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]


def main():
    mc = pd.read_csv(CHECKPOINTS, dtype={"buoy": str})
    total_moving_starts = mc[mc.moving][["date", "buoy"]].drop_duplicates().shape[0]
    mc_m = mc[mc.moving & mc.scored].copy()
    scored_moving_starts = mc_m[["date", "buoy"]].drop_duplicates().shape[0]
    flagged = flagged_moving_starts(mc_m)
    bad_pairs = set(flagged.keys())

    mc_m["clean"] = [(d, b) not in bad_pairs for d, b in zip(mc_m.date, mc_m.buoy)]
    st_all = mc_m[mc_m.method == "stay_put"]
    st_cln = st_all[st_all.clean]

    print(f"Flagged anomalous moving starts: {len(bad_pairs)} / {total_moving_starts} ({scored_moving_starts} scored)")
    for (d, b), tags in flagged.items():
        print(f"  {d}  {b}  {','.join(tags)}")

    print("\nJune-2021 out-of-domain skill sensitivity:")
    skill_out = {}
    for m in ("opus", "astra", "straight_line"):
        sub = mc_m[mc_m.method == m]
        sk_all = 100.0 * (1.0 - weighted_by_date(sub).mean() / weighted_by_date(st_all).mean())
        sk_cln = 100.0 * (1.0 - weighted_by_date(sub[sub.clean]).mean() / weighted_by_date(st_cln).mean())
        skill_out[m] = {"all": round(float(sk_all), 4), "clean": round(float(sk_cln), 4), "diff": round(float(sk_cln - sk_all), 4)}
        print(f"  {m:<14}: all={sk_all:6.2f}  clean={sk_cln:6.2f}  diff={sk_cln - sk_all:+.2f}")

    sy = pd.read_csv(SECOND_YEAR, dtype={"buoy": str})
    sy["clean"] = [(d, b) not in bad_pairs for d, b in zip(sy.date, sy.buoy)]
    print("\nYear-2 search-zone coverage sensitivity:")
    for m in ("pair_best", "pair_even"):
        s = sy[sy.method == m]
        s_cln = s[s.clean]
        p_all, p_cln = float(s.inside.mean()), float(s_cln.inside.mean())
        eq_all, eq_cln = float(by_day(s).coverage.mean()), float(by_day(s_cln).coverage.mean())
        print(
            f"  {m:<12}: pooled {p_all*100:.2f}% -> {p_cln*100:.2f}% ({(p_cln - p_all)*100:+.2f} pp) | "
            f"equal-day {eq_all*100:.2f}% -> {eq_cln*100:.2f}% ({(eq_cln - eq_all)*100:+.2f} pp) | removed={(~s.clean).sum()} rows"
        )

    op_d = weighted_by_date(mc_m[mc_m.method == "opus"]).to_numpy()
    as_d = weighted_by_date(mc_m[mc_m.method == "astra"]).to_numpy()
    st_d = weighted_by_date(st_all).to_numpy()
    ci_ood = ratio_bootstrap(op_d, as_d, st_d)
    print(f"\nRatio-bootstrap 95% CI (clean2021 Opus - Astra): [{ci_ood[0]:+.2f}, {ci_ood[1]:+.2f}]")

    if H2H_CHECKPOINTS.exists():
        h2h = pd.read_csv(H2H_CHECKPOINTS, dtype={"buoy": str})
        h2h_m = h2h[h2h.moving & h2h.scored]
        a1_d = weighted_by_date(h2h_m[h2h_m.entry == "astra-1"]).to_numpy()
        o1_d = weighted_by_date(h2h_m[h2h_m.entry == "opus-1"]).to_numpy()
        sp_d = weighted_by_date(h2h_m[h2h_m.entry == "persistence"]).to_numpy()
        ci_h2h = ratio_bootstrap(a1_d, o1_d, sp_d)
        print(f"Ratio-bootstrap 95% CI (headtohead Astra-1 - Opus-1): [{ci_h2h[0]:+.2f}, {ci_h2h[1]:+.2f}]")


if __name__ == "__main__":
    main()
