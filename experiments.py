from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys

import numpy as np
import pandas as pd
from scipy.stats import ncx2

from assimilation import Settings, solve
from current import prepare, motion
from drift import Fit, drift
from fields import smooth, surface, mix
from replay import MATRIX, distances, VALIDATION
from tracks import LEADS
from validate import datasets, stats
from weather import blend_winds
from wind import STARTS

DATES = STARTS[:-1]


def average_score(pred, truth, spread=3.):
    error = distances(pred,truth)
    sigma = spread*np.sqrt(LEADS/2)
    cdf = ncx2.cdf((np.array([4,8,16,32])[:,None]/sigma)**2,2,(np.nan_to_num(error,nan=1e3)/sigma)[:,None,:]**2)
    probability = np.diff(cdf,axis=1,prepend=0)
    expected = np.sum(probability*MATRIX.T[:4],axis=1)
    survival = np.cumprod(cdf[:,-1],axis=1)
    expected[:,1:] *= survival[:,:-1]
    return expected.sum()


def configs():
    base = Fit()
    yield "forced", base
    yield "linear", replace(base,speed=False,forcing=False)
    yield "joint", replace(base,wave=True,lag=True)
    yield "slab", replace(base,speed=False,forcing=True)
    for key, levels in dict(forcing=[False],wave=[True],lag=[True],geo=[.4,.55,.75,.9],history=[2,4,6],
                            smoothing=[1.5,2.25,4,5],scale=[25.,35.,60.,90.],age=[2.,3.,6.,9.],
                            damping=[.4,2.,4.],rotation=[.2,1.5],noise=[.12,.6,1.],
                            slip=[0.,.25,.6],divergent=[0.,1.],spin_age=[.7,3.],align=[.5,1.],
                            memory=[0.,.2],adapt=[0.,.7],memory_scale=[.8,1.15],
                            extra=[.002,-.002,.002j,-.002j],rate=[.93,1.07],tidal=[.2]).items():
        for x in levels:
            yield f"{key}_{x}",replace(base,**{key:x})


def variants(f,past,group):
    geo = smooth(f.at)
    if group == "flow":
        base = Fit(geo=.7,tidal=.2,history=2,age=5.,scale=50.)
        yield "base",drift(f,base)
        for key,levels in dict(geo=[.55,.65,.8,.9],west=[-2.,1.,2.,3.,5.],flow_variance=[.05,.2,.5,1.],
                               tidal=[0.,.05,.5,1.],tide_prediction=[.5,1.],history=[1,3],lag=[True],
                               align=[.25,.5],scale=[30.,70.],wave=[True],extra=[.001j,.002j,-.002j,.001,-.001],
                               damping=[.5,1.5,3.],age=[3.,7.],speed=[False]).items():
            for level in levels:
                yield f"{key}_{level}",drift(f,replace(base,**{key:level}))
        for level in (.3,.6,1.):
            yield f"nondiv_{level}",drift(f,replace(base,divergent=level,incompressible=level))
    if group == "drift":
        yield "spatial", motion(f,geo,spatial=100.)
        yield "gp", solve(f,Settings(noise=.5))
        for name,params in configs():
            yield name,drift(f,params)
    if group == "weather":
        for w in (0.,.3,.6,1.):
            g=prepare(past,f.at,blend_winds(f.at,w))
            yield f"spatial_{w}",motion(g,geo,spatial=100.)
            yield f"forced_{w}",drift(g)
            yield f"slab_{w}",drift(g,Fit(speed=False))
            yield f"gp_{w}",solve(g,Settings(scale=45.,noise=.5))
    if group == "current":
        yield "geo",drift(f)
        for windage in (0.,.005-.003j,.009-.006j,.012-.009j):
            field=surface(f.at,2.,windage)
            for fraction in (.5,1.):
                for strength in (.65,.85):
                    name = f"direct_{windage}_{fraction}_{strength}"
                    yield name,drift(f,Fit(geo=strength),mix(geo,field,fraction))


def check(case):
    date, group = case
    _,f,past,_,truth = next(datasets([date]))
    rows = []
    for name, z in variants(f,past,group):
        rows.append(dict(date=date,model=name,smooth=average_score(z,truth),**stats(z,truth)))
    return rows


def report(data):
    data["month"] = data.date.astype(str).str[:6]
    metrics = ["points","smooth","close","median","km2","km10","inside10"]
    by_month = data.groupby(["model","month"])[["points","smooth"]].mean().unstack()
    by_month.columns = ['_'.join(c) for c in by_month.columns]
    summary = data.groupby("model")[metrics].mean().join(by_month)
    return summary.sort_values("smooth",ascending=False).round(1)


if __name__ == "__main__":
    group=sys.argv[1]
    dates=sys.argv[2:] or DATES
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=pd.DataFrame([x for batch in pool.map(check,[(d,group) for d in dates]) for x in batch])
    if not sys.argv[2:]:
        data.to_csv(f"results/{group}_validation.csv",index=False)
    print(report(data).to_string())
