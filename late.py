from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from current import Grid, geostrophy
from tracks import CUTOFF, DAY, HOUR
from weather import Wind, blend_winds


def runs(at):
    if at > CUTOFF or at%DAY != 17*HOUR:
        raise ValueError(at)
    start = datetime.fromtimestamp(at,timezone.utc)
    yield "gfs",start+timedelta(hours=1),0
    for lead in range(0,235,6):
        yield "gfs",start+timedelta(hours=7),lead
    for lead in range(0,241,6):
        yield "gefs",start+timedelta(hours=1),lead


def deadline(at):
    return at+12*HOUR-60


def snapshots(at):
    for model,run,lead in runs(at):
        path = Path("data/wind") / f"{model}_{run:%Y%m%d%H}_{lead:03d}.npz"
        with np.load(path) as data:
            if not (int(data["issued"]) == int(run.timestamp()) <= int(data["published"])):
                raise ValueError(path)
            if not int(data["valid"]) == int(run.timestamp())+lead*HOUR:
                raise ValueError(path)
            yield model, int(data["valid"]), int(data["published"]), data["wind"]


def late_winds(at, weight=.6):
    early = blend_winds(at,weight)
    times = early.times
    forecasts = {}
    for model, valid, pub, value in snapshots(at):
        if pub <= deadline(at):
            forecasts[model,valid] = value
    frames = []
    for i,t in enumerate(times):
        base = np.array([early.u[i],early.v[i]])
        if t < at:
            frames.append(base)
            continue
        gfs = forecasts.get(("gfs",t),base)
        gefs = forecasts.get(("gefs",t),base)
        frames.append((1-weight)*gfs+weight*gefs)
    return Wind(times,*np.stack(frames,axis=1))


def late_map(at, smoothing=3., n=2):
    older = [geostrophy(at,smoothing,d) for d in range(1,n)]
    fresh = geostrophy(at,smoothing,0,deadline(at))
    return Grid(np.mean([g.u for g in [fresh]+older],axis=0),np.mean([g.v for g in [fresh]+older],axis=0),fresh.origin)


def at_date(key):
    return int(pd.Timestamp(key+"T17:00Z").timestamp())


def download(group):
    from wind import STARTS, retrieve
    from sea import collect
    if group == "wind":
        work = [item for date in reversed(STARTS) for item in runs(at_date(date))]
        worker = retrieve
        count = 5
    elif group == "sea":
        work = [(datetime.strptime(date,"%Y%m%d").replace(hour=12,tzinfo=timezone.utc),21,"ssh") for date in reversed(STARTS)]
        worker = collect
        count = 1
    else:
        raise ValueError(group)
    with ThreadPoolExecutor(max_workers=count) as pool:
        for i,res in enumerate(pool.map(worker,work),1):
            if i%100 == 0 or i == len(work):
                print(group,i,len(work),flush=True)


if __name__ == "__main__":
    download(sys.argv[1])
