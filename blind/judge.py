import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from protocol import CODE, DATES, DAY, HISTORY, LOCK, LEADS, METHODS, RULES, RESULTS, epoch, utc, sha
from commitment import cohort
from reveal import verify_reveal,observations
from audit_score import recorded,independent,cross_check

sys.path.insert(0,str(CODE))
from tracks import Track,eligible
from replay import grade,observe

MODES=("main","strict")


def to_tracks(date,observed,strict):
    at=epoch(date)
    data=pd.read_csv(HISTORY/date/"training.csv",dtype={"spotterId":str})
    if not (data["epoch [s]"]<at).all() or not (observed["epoch [s]"]>=at).all():
        raise ValueError("Gap in time split")
    if strict:
        observed=observed[~observed["epoch [s]"].isin([at+day*DAY for day in LEADS])]
    reports=pd.concat([data,observed],ignore_index=True).sort_values("epoch [s]")
    merged={}
    for key,part in reports.groupby("spotterId"):
        times=part["epoch [s]"].to_numpy(dtype=np.int64)
        xy=part.longitude.to_numpy()+1j*part.latitude.to_numpy()
        tr=Track(times,xy)
        if not eligible(tr,at) or np.any(times[1:]<=times[:-1]) or not np.isfinite(xy).all():
            raise ValueError((date,key))
        merged[key]=tr
    if len(merged)!=cohort(date)["selected"]:
        raise ValueError(date)
    return merged


def predicted(date,method):
    frame=pd.read_csv(LOCK/date/f"{method}.csv",dtype={"spotterId":str})
    result={}
    for key,part in frame.groupby("spotterId"):
        if part.day.to_list()!=LEADS:
            raise ValueError("Wrong order")
        result[key]=(part.longitude.to_numpy()+180)%360-180+1j*part.latitude.to_numpy()
    return result


def evaluate(date,truth,forecast):
    at=epoch(date)
    if all(observe(track,at+LEADS[0]*DAY) is None for track in truth.values()):
        return pd.DataFrame(columns=["spotterId","day","forecast_lon","forecast_lat","actual_lon","actual_lat","source","km","points"])
    return grade(truth,forecast,at=at)


def measure(date,method,mode,truth,samples):
    forecast=predicted(date,method)
    result=evaluate(date,truth,forecast)
    audit=independent(date,method,mode=="strict",samples)
    total=cross_check(result,audit)
    index=pd.MultiIndex.from_product([sorted(truth),LEADS],names=["spotterId","day"])
    full=result.set_index(["spotterId","day"]).reindex(index).reset_index()
    full["points"]=full.points.fillna(0).astype(int)
    full["verified"]=full.km.notna()
    full["survived"]=full.km.le(32).groupby(full.spotterId).cummin().astype(bool)
    full["available"]=[observe(truth[key],epoch(date)+day*DAY) is not None for key,day in index]
    full["source"]=["missing" if not avail else "after gap" if not seen else
                    "exact" if mode=="main" and epoch(date)+day*DAY in samples[key] else "interpolated"
                    for (key,day),avail,seen in zip(index,full.available,full.verified,strict=True)]
    full["forecast_lon"]=[forecast[key][LEADS.index(day)].real for key,day in index]
    full["forecast_lat"]=[forecast[key][LEADS.index(day)].imag for key,day in index]
    full["time"]=[utc(epoch(date)+day*DAY) for key,day in index]
    full.insert(0,"method",method)
    full.insert(0,"mode",mode)
    full.insert(0,"date",date)
    count=len(truth)
    may_score=full[full.day==10]
    complete=may_score.loc[may_score.verified,"spotterId"]
    row=dict(date=date,mode=mode,method=method,selected=count,complete=len(complete),
             verified=int(full.verified.sum()),available=int(full.available.sum()),survived_10=int(may_score.survived.sum()),
             points=int(full.points.sum()),audit_points=total,points_per_88=total*88/count,
             complete_points=int(full.loc[full.spotterId.isin(complete),"points"].sum()),
             median_km=full.km.median(),median_d2=full.loc[full.day==2,"km"].median(),median_d10=may_score.km.median())
    return full,row


def judge(expected,folder=RESULTS):
    meta=verify_reveal(expected)
    results,summary=[],[]
    for date in DATES:
        n=meta["counts"][date]
        if not n:
            for mode in MODES:
                for method in METHODS:
                    summary.append(dict(date=date,method=method,mode=mode,selected=0))
            continue
        observed=observations(date)
        keys=set(pd.read_csv(HISTORY/date/"training.csv",dtype={"spotterId":str}).spotterId)
        samples=recorded(date,keys)
        for mode in MODES:
            truth=to_tracks(date,observed,mode=="strict")
            for method in METHODS:
                full,row=measure(date,method,mode,truth,samples)
                results.append(full)
                summary.append(row)
    metrics=pd.DataFrame(summary)
    checkpoints=pd.concat(results,ignore_index=True)
    keys=["date","mode","spotterId","day"]
    if checkpoints.duplicated(keys+["method"]).any() or len(checkpoints)!=meta["positions_per_method"]*len(METHODS)*len(MODES):
        raise ValueError("Incomplete forecast comparisons")
    if (checkpoints.groupby(keys).verified.nunique()!=1).any():
        raise ValueError("Different coverage by method")
    folder.mkdir(parents=True,exist_ok=True)
    for filename,df in [("scores.csv",metrics),("checkpoints.csv",checkpoints)]:
        path=folder/filename
        data=df.to_csv(index=False,float_format="%.10g",lineterminator="\n").encode()
        if path.exists() and path.read_bytes()!=data:
            raise ValueError("Reproduction mismatch for "+filename)
        if not path.exists():
            path.write_bytes(data)
    print("Raw totals")
    print(metrics[metrics["mode"]=="main"].pivot(index="date",columns="method",values="points").reindex(columns=METHODS))
    print("Strict interpolation totals")
    print(metrics[metrics["mode"]=="strict"].pivot(index="date",columns="method",values="points").reindex(columns=METHODS))
    print("Agreed on all",int(checkpoints.verified.sum()),"verified checkpoint errors and awards.")
    print(len(checkpoints),"rows",sha(folder/"checkpoints.csv"))
    return metrics,checkpoints


if __name__=="__main__":
    judge(sys.argv[1])
