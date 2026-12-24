from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from dataclasses import replace
import sys

import numpy as np
import pandas as pd

from current import prepare
from drift import drift
from ensemble import BASE, center, set_forecast
from experiments import average_score
from fields import smooth
from replay import distances, points, observe
from tracks import TRAIN, DAY, CUTOFF, load_tracks, history, LEADS
from validate import targets

EXTRA = tuple(f"202111{d:02d}" for d in range(13,21))


def fetch():
    from wind import retrieve
    from waves import collect as wave
    from sea import collect as ocean
    dates = [datetime.strptime(d,"%Y%m%d").replace(tzinfo=timezone.utc) for d in EXTRA]
    work = [(retrieve,(model,d.replace(hour=cycle),lead)) for d in dates
            for model,cycle in (("gfs",12),("gefs",6)) for lead in range(0,259-cycle,6)]
    work += [(wave,(d.replace(hour=12),lead)) for d in dates for lead in range(0,247,6)]
    work += [(wave,(d.replace(hour=12)-timedelta(hours=k*6),0)) for d in dates for k in range(1,26)]
    work = list(dict.fromkeys(work))
    with ThreadPoolExecutor(max_workers=2) as hydro, ThreadPoolExecutor(max_workers=5) as air:
        sea = [hydro.submit(ocean,(d.replace(hour=12),21,"ssh")) for d in dates[:2]]
        jobs = [air.submit(fn,arg) for fn,arg in work]
        for i,job in enumerate(jobs,1):
            job.result()
            if i%100 == 0 or i == len(work):
                print(i,len(work),flush=True)
        for job in sea:
            job.result()


def alternatives(f):
    members = set_forecast(f)
    yield "ensemble", center(list(members.values()))
    yield from members.items()
    for wind in (-.003,-.0015,.0015,.003,-.002j,.002j):
        yield f"wind_{wind}",drift(f,replace(BASE,extra=wind))
    yield "no_map", drift(f,replace(BASE,geo=0.))
    yield "fixed", drift(f,replace(BASE,direct=.022-.004j,speed=False,forcing=False))


def evaluate():
    tracks = load_tracks(TRAIN)
    rows = []
    for date in EXTRA:
        at = int(pd.Timestamp(date+"T17:00Z").timestamp())
        f = prepare(history(tracks,at),at)
        truth = targets(tracks,f.names,at)
        for i,lead in enumerate(LEADS):
            if at+lead*DAY==CUTOFF:
                for j,key in enumerate(f.names):
                    if np.isfinite(truth[j,:i]).all():
                        value = observe(tracks[key],CUTOFF,"linear")
                        if value is not None:
                            truth[j,i] = value
        assert np.all(np.isnan(truth[:,at+LEADS*DAY>CUTOFF]))
        for model, pred in alternatives(f):
            error = distances(pred,truth)
            score = points(np.nan_to_num(error,nan=1e6))
            for j,lead in enumerate(LEADS):
                valid = np.isfinite(error[:,j])
                if np.any(valid):
                    rows.append(dict(date=date,model=model,lead=lead,count=int(valid.sum()),points=score[:,j].sum(),
                                     median_km=np.median(error[valid,j]),under16=(error[:,j]<16).sum(),
                                     under32=(error[:,j]<=32).sum()))
    df = pd.DataFrame(rows)
    df.to_csv("results/recent.csv",index=False)
    print(df.groupby("model").agg(points=("points","sum"),under16=("under16","sum"),
          under32=("under32","sum"),error=("median_km","mean")).sort_values("under16",ascending=False).round(1))


if __name__ == "__main__":
    if "get" in sys.argv:
        fetch()
    evaluate()
