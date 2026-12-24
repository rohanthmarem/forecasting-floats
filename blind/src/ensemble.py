from dataclasses import replace

import numpy as np

from drift import Fit, drift
from fields import smooth, mix
from late import late_map
from tracks import advance, displacement, LEADS


BASE = Fit(geo=.7,tidal=.2,history=2,age=5.,scale=50.,divergent=.6,incompressible=.6)


def field_for(f,cfg,delay=False):
    if delay:
        return late_map(f.at,cfg.smoothing,cfg.history)
    return smooth(f.at,cfg.smoothing,cfg.history)


def members():
    yield "balanced",BASE
    yield "local",replace(BASE,divergent=.3,incompressible=.3,scale=35.,age=3.25,history=1,geo=.6,smoothing=2.5)
    yield "regional",replace(BASE,divergent=.9,incompressible=.9,scale=70.,age=7.,history=3,geo=.75,smoothing=3.5)
    yield "wind",replace(BASE,extra=.001+.001j,lag=True,tidal=.5,speed=False)
    yield "waves",replace(BASE,wave=True,tidal=.5,geo=.65,slip=0.,tide_prediction=1.)
    yield "shear",replace(BASE,tidal=.5,align=.3,flow_variance=.06,west=1.,geo=.8)
    yield "smooth",replace(BASE,age=4.,noise=.55,smoothing=4.,geo=.85,rotation=1.3,divergent=0.,incompressible=0.)
    yield "steady",replace(BASE,age=6.5,slip=.2,geo=.65,noise=.15,rate=1.05,damping=.6,smoothing=2.5)


def center(paths, box=None):
    z = np.array(paths)
    origin = z.mean(axis=0)
    if box is None:
        return origin
    km = displacement(origin,z)
    scale = box*np.sqrt(LEADS/2)
    shift = np.zeros_like(origin)
    for _ in range(8):
        w = 1/(1+(abs(km-shift)/scale)**2)
        shift = np.sum(km*w,axis=0)/w.sum(axis=0)
    return advance(origin,shift)


def set_forecast(f,delay=False):
    predictions = {}
    for name,settings in members():
        field = field_for(f,settings,delay)
        predictions[name] = drift(f,settings,field)
    return predictions


def summaries(paths):
    raw = list(paths.values())
    yield "mean", center(raw)
    yield "robust", center(raw,8.)
    yield "mode", center(raw,4.)
    yield "weighted", center(raw+[paths["balanced"]]*4,8.)
    yield "short",center([paths[name] for name in ("balanced","wind","waves","shear")])
