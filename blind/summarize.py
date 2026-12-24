import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from protocol import LEADS, METHODS, RULES, DATES, RESULTS, write_json
from judge import MODES


def frames(folder):
    score=pd.read_csv(folder/"scores.csv",dtype={"date":str})
    details=pd.read_csv(folder/"checkpoints.csv",dtype={"date":str,"spotterId":str})
    if len(score)!=len(DATES)*len(METHODS)*len(MODES):
        raise ValueError("Missing date or method")
    if not (score.loc[score.selected>0,"points"]==score.loc[score.selected>0,"audit_points"]).all():
        raise ValueError("Audited totals differ")
    return score,details


def summarize(folder=RESULTS):
    score,details=frames(folder)
    reference=RULES["reference_points"]
    first=details.groupby("spotterId").date.transform("min")
    details["first"]=details.date==first
    details["complete"]=details.groupby(["mode","date","method","spotterId"]).verified.transform("all")
    methods=[]
    leads=[]
    pairs=[]
    for mode in MODES:
        rows=score[(score["mode"]==mode)&(score.selected>0)]
        raw=rows.pivot(index="date",columns="method",values="points")
        for name in METHODS:
            single=rows[rows.method==name]
            tests=details[(details["mode"]==mode)&(details.method==name)]
            full=single[single.selected==90]
            selected=single.selected.sum()
            total=single.points.sum()
            if not total==tests.points.sum():
                raise ValueError(name)
            methods.append(dict(mode=mode,method=name,dates=len(single),selected=selected,unique=tests.spotterId.nunique(),
                                complete=single.complete.sum(),verified=single.verified.sum(),actual=single.available.sum(),
                                points=total,avg=single.points.mean(),median=single.points.median(),
                                low=single.points.min(),high=single.points.max(),n_above_498=(single.points>reference).sum(),
                                n_equal_498=(single.points==reference).sum(),mean_90_only=full.points.mean(),
                                median_90_only=full.points.median(),n_90_only=len(full),n_90_above_498=(full.points>reference).sum(),
                                points_per_88=single.points_per_88.mean(),pooled_per_88=total*88/selected,
                                first_points=tests.loc[tests["first"],"points"].sum(),complete_points=single.complete_points.sum(),
                                median_d2=tests.loc[tests.day==2,"km"].median(),median_d10=tests.loc[tests.day==10,"km"].median(),
                                survived_10=single.survived_10.sum(),median_all_km=tests.km.median()))
            for d in LEADS:
                at=tests[tests.day==d]
                leads.append(dict(mode=mode,method=name,day=d,verified=at.verified.sum(),reported=at.available.sum(),
                                  exact=(at.source=="exact").sum(),points=at.points.sum(),survived=at.survived.sum(),
                                  within_32=(at.km<=32).sum(),within_4=(at.km<4).sum(),
                                  median_km=at.km.median(),mean_km=at.km.mean(),q1_km=at.km.quantile(.25),
                                  q3_km=at.km.quantile(.75),first_median_km=at.loc[at["first"],"km"].median(),
                                  complete_median_km=at.loc[at.complete,"km"].median()))
            if name==RULES["primary"]:
                continue
            diff=raw[RULES["primary"]]-raw[name]
            omit=(diff.sum()-diff)/(len(diff)-1)
            pairs.append(dict(mode=mode,control=name,wins=(diff>0).sum(),ties=(diff==0).sum(),losses=(diff<0).sum(),
                              gap_mean=diff.mean(),gap_median=diff.median(),gap_min=diff.min(),gap_max=diff.max(),
                              gap_without_best_date=omit.min(),gap_without_worst_date=omit.max(),
                              pooled_relative_gain=raw[RULES["primary"]].sum()/raw[name].sum()-1))
    for fn,rows in [("aggregate.csv",methods),("lead.csv",leads),("paired.csv",pairs)]:
        payload=pd.DataFrame(rows).to_csv(index=False,lineterminator="\n",float_format="%.10g").encode()
        file=folder/fn
        if file.exists() and file.read_bytes()!=payload:
            raise ValueError("Different summary")
        if not file.exists():
            file.write_bytes(payload)
    return pd.DataFrame(methods),pd.DataFrame(leads),pd.DataFrame(pairs)


if __name__=="__main__":
    aggregates,lead,paired=summarize()
    print(aggregates.set_index(["mode","method"]).round(2).T.to_string())
    print(paired.round(3).to_string(index=False))
    print(lead[(lead["mode"]=="main")&(lead.method=="noon")].round(2).to_string(index=False))
