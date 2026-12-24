from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import BASE, DATES, LOCK, METHODS, RULES, RESULTS, REVEAL, sha
from commitment import COMMIT, verify
from reveal import verify_reveal
from reproduce_blind import DIGEST
from summarize import frames


def read(name):
    return pd.read_csv(RESULTS/name,dtype={"spotterId":str})


def test_locked_inputs_and_reveal_order():
    meta=verify_reveal(DIGEST)
    assert len(meta["sha256"])==2250
    assert meta["positions_per_method"]==3720
    assert sha(COMMIT)==DIGEST
    assert len(list(REVEAL.glob("*/raw/*.csv.gz")))==45
    assert min(json.loads(p.read_text())["retrieved"] for p in REVEAL.glob("*/raw/*.json"))>meta["committed_utc"]
    with pytest.raises(ValueError):
        verify("a"*64)


def test_primary_and_whole_fleet():
    score,detail=frames(RESULTS)
    main=score[score["mode"]=="main"]
    expected={
        "noon":[521,368,594,415,None,301,425,569,86,308],
        "gps":[423,446,461,342,None,98,118,277,46,370],
        "velocity":[152,372,717,329,None,335,106,385,58,485],
        "persistence":[59,264,770,341,None,284,202,334,2,194]}
    for name in METHODS:
        rows=main[main.method==name].set_index("date").loc[DATES]
        assert [int(v) if pd.notna(v) else None for v in rows.points]==expected[name]
        assert rows.selected.sum()==744 and rows.complete.sum()==732 and rows.verified.sum()==3673
        assert rows.loc[RULES["primary_date"],"complete"]==89
    strict=score[(score["mode"]=="strict")&(score.method=="noon")]
    assert strict.loc[strict.date==RULES["primary_date"],"points"].item()==370
    assert (strict.points>498).sum()==3
    assert len(detail)==29760 and detail.verified.sum()==29384


def test_controls_and_scoring_stops():
    _,detail=frames(RESULTS)
    paired=detail.groupby(["mode","spotterId","date","day"])
    assert paired.method.nunique().eq(4).all()
    assert paired.verified.nunique().eq(1).all()
    assert paired.actual_lon.nunique().le(1).all()
    assert paired.actual_lat.nunique().le(1).all()
    assert detail.loc[~detail.survived,"points"].eq(0).all()
    order=detail.sort_values("day")
    survival=order.survived.astype(int).groupby([order["mode"],order.method,order.spotterId,order.date])
    assert survival.diff().dropna().le(0).all()
    assert detail.loc[detail["mode"]=="strict","source"].ne("exact").all()


def test_unweighted_and_full_size():
    data=read("aggregate.csv")
    main=data[(data["mode"]=="main")&(data.method=="noon")].iloc[0]
    assert main.avg==pytest.approx(3587/9)
    assert main["median"]==415 and main.low==86 and main.high==594
    assert main.mean_90_only==pytest.approx(3501/8)
    assert main.n_90_above_498==3 and main.n_90_only==8
    assert main.points_per_88==pytest.approx((3501/90+86/24)*88/9)
    assert main.median_d2==pytest.approx(13.193419,abs=1e-5)
    assert main.median_d10==pytest.approx(70.894405,abs=1e-5)


def test_diagnostics():
    stats=read("tracks.csv")
    assert len(stats)==744 and stats.spotterId.nunique()==190
    assert stats["first"].sum()==190
    assert stats[stats["first"]][METHODS].sum().tolist()==[1093,1027,1170,960]
    assert len(stats[stats.persistence==190])==7
    assert stats.loc[stats.persistence==190,"max_offset_10d"].max()<.4
    day=read("per_day.csv")
    winners=day[day.lowest_median]
    assert len(winners)==45 and winners.method.eq("noon").all()
    primary=day[day.date==RULES["primary_date"]].pivot(index="day",columns="method",values="running_points")
    assert primary.loc[8,["noon","gps"]].to_list()==[313,266]
    assert primary.loc[10,["noon","gps"]].to_list()==[368,446]


def test_date_resampling_and_near_stationary_tracks():
    from robustness import resample_dates
    assert resample_dates([5,-1])==(-1,5)
    assert resample_dates([1,1,1])==(1,1)
    pairs=read("posthoc_dates.csv").set_index("control")
    assert pairs.loc["velocity","date_bootstrap_p025"]<0<pairs.loc["velocity","date_bootstrap_p975"]
    assert pairs.loc["velocity","wins"]==5
    assert pairs.loc["gps","wins"]==7
    cuts=read("posthoc_motion.csv")
    for group,t in cuts.groupby("group"):
        cols=["n",*METHODS]
        assert t[cols].iloc[0].equals(t[cols].iloc[1:].sum())
    first=cuts[cuts.group=="first_appearance"].set_index("exploratory_subset")
    assert first.loc["p90_last_3d_at_most_400m",["n",*METHODS]].to_list()==[4,197,66,760,760]
    assert first.loc["p90_last_3d_above_400m",["n",*METHODS]].to_list()==[186,896,961,410,200]
