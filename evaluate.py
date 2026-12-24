from pathlib import Path

import numpy as np
import pandas as pd

import independent
from freeze import METHODS, FOLDER, PRIMARY, confirm_files, utc
from replay import grade, read_submission, observe, distances
from tracks import CUTOFF, DAY, HOUR, LEADS, Track, eligible, load_tracks

FULL = Path("data/competition.csv")
EXTRA = Path(independent.ENDPOINTS)
END = CUTOFF + 10*DAY
OUTPUT = Path("results")
RADIUS = 6371.0088


def observations():
    released = load_tracks(FULL)
    verified = dict(released)
    extra = pd.read_csv(EXTRA)
    final = extra[extra.time == "2021-12-02T17:00:00Z"]
    if len(final)!=75 or not final.spotterId.is_unique or not final.archive_trajectory_id.is_unique:
        raise ValueError("Endpoint layout")
    for row in final.itertuples():
        k=row.spotterId
        tr = released[k]
        if not (eligible(tr,CUTOFF) and tr.t[-1] < END and END-tr.t[-1] < HOUR):
            raise ValueError(k)
        verified[k] = Track(np.append(tr.t,END), np.append(tr.z,row.lon+1j*row.lat))
    return released,verified


def gaps(released,verified):
    rows=[]
    for key,tr in released.items():
        if not eligible(tr,CUTOFF):
            continue
        for d in LEADS:
            moment=CUTOFF+DAY*d
            known=tr.before(moment)
            actual=observe(verified[key],moment)
            extrapolated=observe(known,moment,"linear")
            if extrapolated is None:
                raise ValueError(f"No short extrapolation for {key} on {d}")
            rows.append(dict(spotterId=key,day=d,lag_s=moment-known.t[-1],
                             basis="DARPA" if d<10 else ("archive" if actual is not None else "missing"),
                             linear_m=1000*distances(extrapolated,actual) if actual is not None else None,
                             last_m=1000*distances(known.z[-1],actual) if actual is not None else None))
    return pd.DataFrame(rows)


def crosscheck(detail, pred_path, with_archive):
    independent_rows = independent.score(pred_path,with_archive)
    if len(detail)!=len(independent_rows):
        raise ValueError("Independent coverage mismatch")
    for row in detail.itertuples():
        km, award, alive = independent_rows[row.spotterId,row.day]
        if abs(km-row.km)>1e-7 or award!=row.points or alive!=row.still_eligible:
            raise ValueError(f"Inconsistent points {row.spotterId} day {row.day}")


def score_model(name, released, verified):
    pred_path=FOLDER/f"{name}.csv"
    forecast=read_submission(pred_path)
    detail=grade(verified,forecast)
    detail["source"]=np.where(detail.day==10,"Sofar hourly archive","DARPA interpolation")
    detail["still_eligible"]=detail.km.le(32).groupby(detail.spotterId).cummin()
    early=detail[detail.day<10]
    crosscheck(early,pred_path,False)
    crosscheck(detail,pred_path,True)
    if len(early)!=352 or len(detail)!=427:
        raise ValueError("Unexpected coverage")
    estimates=grade(verified,forecast,end="linear")
    if len(estimates)!=440:
        raise ValueError("Unexpected number of estimates")
    missing=estimates[estimates.source=="linear"].copy()
    if len(missing)!=13:
        raise ValueError("Missing data count")
    eligible_at_eight=set(early[early.still_eligible & (early.day==8)].spotterId)
    missing["eligible_before_final"]=missing.spotterId.isin(eligible_at_eight)
    possible=int(missing.eligible_before_final.sum())
    detail["scoring_time_utc"]=[utc(CUTOFF+d*DAY) for d in detail.day]
    detail.to_csv(OUTPUT/f"{name}_checkpoints.csv",index=False,float_format="%.9f")
    missing=missing.rename(columns={"actual_lat":"estimated_lat","actual_lon":"estimated_lon",
                                    "points":"estimated_points","km":"estimated_error_km"})
    missing.to_csv(OUTPUT/f"{name}_missing.csv",index=False,float_format="%.9f")
    held=grade(verified,forecast,end="last")
    approx=grade(released,forecast,end="linear")
    minimum = int(detail.points.sum())
    complete_ids=detail.loc[detail.day==10,"spotterId"]
    full_points=detail[detail.spotterId.isin(complete_ids)].points.sum()
    if len(complete_ids)!=75:
        raise ValueError("Expected 75 full trajectories")
    best_two=detail.groupby("spotterId").points.sum().nlargest(2).sum()
    summary=dict(model=name,days_2_to_8=int(early.points.sum()),day10_linked=int(minimum-early.points.sum()),
                 verified_total=minimum,complete_75_only=int(full_points),without_top_two=int(minimum-best_two),
                 missing_eligible=possible,upper_bound=minimum+100*possible,
                 estimate_linear=int(estimates.points.sum()),estimate_hold=int(held.points.sum()),
                 all_88_extrapolated=int(approx.points.sum()))
    stress=[]
    for earth in (6356.752,6371.,RADIUS,6378.137):
        values=independent.score(pred_path,True,earth)
        stress.append(dict(model=name,earth_radius_km=earth,through_day_8=sum(a for (_,d),(_,a,_) in values.items() if d<10),
                           combined=sum(a for _,a,_ in values.values()),
                           complete_75_only=sum(a for (k,_),(_,a,_) in values.items() if (k,10) in values)))
    cut=np.array([4.,8.,16.,32.])
    overview=[]
    for d,rows in detail.groupby("day"):
        overview.append(dict(model=name,day=d,n=len(rows),points=int(rows.points.sum()),survivors=int(rows.still_eligible.sum()),
                             earning_points=int((rows.points>0).sum()),median_km=float(rows.km.median()),
                             within_4=int((rows.km<4).sum()),within_16=int((rows.km<16).sum()),
                             nearest_boundary_m=float(1000*np.min(abs(rows.km.to_numpy()[:,None]-cut)))))
    return summary,stress,overview


def evaluate():
    manifest = confirm_files(FOLDER)
    if manifest["primary"]!=PRIMARY:
        raise ValueError("Primary forecast changed")
    released,verified=observations()
    gap_audit=gaps(released,verified)
    gap_audit.to_csv(OUTPUT/"extrapolation_checks.csv",index=False,float_format="%.5f")
    totals,stress,breakdown=[],[],[]
    for name in METHODS:
        frame=pd.read_csv(FOLDER/f"{name}.csv",dtype=str)
        frame["spotterId"]=frame.spotterId.str.removeprefix("SPOT-").astype(int)
        if not frame.spotterId.is_unique:
            raise ValueError("Ambiguous numeric alias")
        frame.to_csv(OUTPUT/f"{name}_numeric_ids.csv",index=False)
        summary, checks, daily = score_model(name,released,verified)
        totals.append(summary)
        stress.extend(checks)
        breakdown.extend(daily)
    df = pd.DataFrame(totals)
    df.to_csv(OUTPUT/"scores.csv",index=False)
    pd.DataFrame(stress).to_csv(OUTPUT/"radius.csv",index=False)
    daily = pd.DataFrame(breakdown)
    daily.to_csv(OUTPUT/"checkpoints.csv",index=False,float_format="%.5f")
    print(df.to_string(index=False))
    print(daily[daily.model==PRIMARY].round(3).to_string(index=False))
    print(gap_audit.groupby("basis").linear_m.agg(["count","median","max"]).round(1).to_string())
    print("Both scoring implementations match on all 427 available checkpoints per forecast.")
    return df


if __name__=="__main__":
    evaluate()
