from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from current import Grid, geostrophy, ocean_field, sea_data
from weather import Wind, blend_winds
from tracks import CUTOFF, HOUR


@lru_cache(maxsize=3)
def wave_field(at, exponent=3):
    if at > CUTOFF:
        raise ValueError("Invalid issue time")
    run = pd.Timestamp(at,unit="s",tz="UTC").normalize()+pd.Timedelta(hours=12)
    times, data = [], []
    for lead in range(-150,247,6):
        cycle = run+pd.Timedelta(hours=min(0,lead))
        step = max(lead,0)
        name = Path(f"data/waves/wave_{cycle:%Y%m%d%H}_{step:03d}.npz")
        with np.load(name) as src:
            if not (int(cycle.timestamp()) == src["issued"] <= src["published"] <= at):
                raise ValueError(f"Unavailable wave model {name}")
            times.append(int(src["valid"]))
            height, period, azimuth = src["fields"]
        factor = np.clip((height/2.5)**2*(10/np.maximum(period,3))**exponent,0,6)
        data.append(-factor*1j*np.exp(-1j*np.deg2rad(azimuth)))
    if not (np.diff(times)==6*HOUR).all():
        raise ValueError("Wave model steps")
    return Wind(np.array(times), np.stack(data).real, np.stack(data).imag)


@lru_cache(maxsize=12)
def smooth(at, smoothing=3., ndays=1):
    layers = [geostrophy(at,smoothing,k+1) for k in range(ndays)]
    return Grid(np.mean([g.u for g in layers],axis=0),np.mean([g.v for g in layers],axis=0),layers[0].origin)


@lru_cache(maxsize=4)
def surface(at, smoothing=2., windage=.009-.006j):
    wind = blend_winds(at)
    speeds = []
    for lead in (0,6,12,18):
        data = sea_data(at, 1, "ice", lead)
        lon, lat = data["lon"], data["lat"]
        xy = lon[None,:]+1j*lat[:,None]
        flow = ocean_field(data["ssu"])+1j*ocean_field(data["ssv"])
        if windage:
            air = wind(int(data["valid"])-3*HOUR,xy)
            flow -= windage*air
        speeds.append(flow)
    current = gaussian_filter(np.mean(speeds,axis=0),(smoothing,smoothing*1.25))
    return Grid(current.real,current.imag,xy[0,0])


def mix(a, b, weight):
    if a.origin != b.origin:
        raise ValueError("Unequal grids")
    return Grid((1-weight)*a.u+weight*b.u, (1-weight)*a.v+weight*b.v, a.origin)
