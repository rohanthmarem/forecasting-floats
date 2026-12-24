from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from tracks import CUTOFF, DAY, HOUR, KM, LEADS, advance, displacement, eligible
from weather import blend_winds


def sea_data(at, days=1, model="ssh", lead=21, available=None):
    date = pd.Timestamp(at-days*DAY, unit="s", tz="UTC")
    p = Path(f"data/sea/{model}_{date:%Y%m%d}_{lead:03d}.npz")
    limit = at if available is None else available
    if at > CUTOFF or limit > at+12*HOUR-60 or days < 0:
        raise ValueError("Invalid archive time")
    with np.load(p) as f:
        issued = int(f["issued"])
        if not (issued == at-days*DAY-5*HOUR <= int(f["published"]) <= limit):
            raise ValueError(f"Unavailable at cutoff: {p}")
        if int(f["valid"]) != issued+lead*HOUR or (available is None and int(f["valid"]) > at):
            raise ValueError(f"Unavailable at cutoff: {p}")
        return {k: f[k] for k in f.files}


def ocean_field(values):
    land = values == -30000
    closest = distance_transform_edt(land, return_distances=False, return_indices=True)
    return values[tuple(closest)]*.001


@dataclass
class Grid:
    u: np.ndarray
    v: np.ndarray
    origin: complex

    def __call__(self, z):
        z = np.asarray(z)
        offset = (z.ravel()-self.origin)/.08
        idx = (offset.imag, offset.real)
        uv = [map_coordinates(arr, idx, order=1, mode="nearest") for arr in (self.u, self.v)]
        return (uv[0]+1j*uv[1]).reshape(z.shape)


@lru_cache(maxsize=16)
def geostrophy(at, width=1.5, days=1, available=None):
    s = sea_data(at, days, available=available)
    height = ocean_field(s["surf_el"])
    lat = np.deg2rad(s["lat"][:, None])
    grad_y, grad_x = np.gradient(gaussian_filter(height, (width, 1.25*width)))
    coriolis = 2*7.292115e-5*np.sin(lat)
    scale = 9.80665/coriolis/(KM*80)
    return Grid(-grad_y*scale, grad_x*scale/np.cos(lat), s["lon"][0]+1j*s["lat"][0])


@dataclass
class Fleet:
    at: int
    names: list
    t: np.ndarray
    z: np.ndarray
    velocity: np.ndarray
    wind: object
    recent: np.ndarray
    tide: np.ndarray
    wind_lag: np.ndarray
    direct: np.ndarray


def prepare(past, at, wind=None, days=6):
    if any(tr.t[-1] >= at for tr in past.values()):
        raise ValueError("Noncausal observations")
    wind = wind or blend_winds(at)
    keys = [k for k, tr in past.items() if eligible(tr, at)]
    t = np.array([past[k].t[-1] for k in keys])[:, None]+np.arange(-days*24, 1)*HOUR
    z = np.array([np.interp(ti, past[k].t, past[k].z) for ti, k in zip(t, keys)])
    vel = displacement(z[:, :-1], z[:, 1:])/3.6
    pos = (z[:, 1:]+z[:, :-1])/2
    valid = []
    for k, ti in zip(keys, t):
        times = past[k].t
        j = times.searchsorted(ti[:-1]).clip(1, len(times)-1)
        valid.append((times[j]-times[j-1] < 5*HOUR) & (ti[:-1]>=times[0]))
    vel[~np.asarray(valid)] = np.nan
    tm = (t[:, 1:]+t[:, :-1])/2
    direct = wind(tm, pos)
    recent = (tm-at)/DAY
    rate = 2*7.292115e-5*np.sin(np.deg2rad(pos.imag))
    tide = np.exp(-1j*rate*(tm-at))
    lagged = np.empty_like(direct)
    lagged[:, 0] = direct[:, 0]
    for j in range(1, direct.shape[1]):
        lagged[:, j] = .85*lagged[:, j-1]+.15*direct[:, j]
    return Fleet(at, keys, t, z, vel, wind, recent, tide, lagged, direct)


def mean(values, weights):
    w = np.where(np.isfinite(values), weights, 0)
    return np.sum(np.nan_to_num(values)*w, axis=1)/np.maximum(w.sum(axis=1), 1e-10)


def estimate_wind(fleet, ocean_motion=0, local=0., lagged=False):
    flow = fleet.velocity-ocean_motion
    forcing = fleet.direct
    x = forcing[:, 24:]-forcing[:, :-24]
    y = flow[:, 24:]-flow[:, :-24]
    weights = np.isfinite(y)/(1+(np.nan_to_num(abs(y-.02*x))/.3)**2)
    x = np.stack([x, (fleet.wind_lag-forcing)[:, 24:]-(fleet.wind_lag-forcing)[:, :-24]], axis=-1)
    if not lagged:
        x[..., 1] = 0
    op = x.conj().swapaxes(-1,-2)*weights[:,None,:]
    gram = op@x
    rhs = (op@np.nan_to_num(y[...,None]))[...,0]
    scale = np.median(gram[:,0,0].real)
    base = np.linalg.solve(gram.sum(axis=0)+scale*np.diag([.1, .5]), rhs.sum(axis=0))
    if not local:
        return base[0], base[1]
    prior = np.diag([1.,1.])*scale/local
    fitted = np.linalg.solve(gram+prior, (rhs+prior@base)[...,None])[...,0]
    return fitted[:, 0], fitted[:, 1]


def motion(fleet, field, geo=.6, drag=None, local=0., lagged=False, decay=5., span=1.3, inertial=0., spatial=0.):
    z = fleet.z[:, -1].copy()
    end = fleet.t[:, -1]
    pos = (fleet.z[:, 1:]+fleet.z[:, :-1])/2
    current = field(pos)*geo
    alpha, beta = estimate_wind(fleet, current, local, lagged) if drag is None else (drag, 0j)
    leeway = np.asarray(alpha)[...,None]*fleet.direct + np.asarray(beta)[...,None]*(fleet.wind_lag-fleet.direct)
    residual = fleet.velocity - leeway - current
    weights = np.exp(fleet.recent/span)
    oscillation = mean((residual-mean(residual,weights)[:,None])*fleet.tide.conj(),weights)*inertial
    residual -= oscillation[:,None]*fleet.tide
    velocity = mean(residual, weights)
    if spatial:
        delta = abs(displacement(z[:,None],z[None,:]))
        w = np.exp(-.5*(delta/spatial)**2)
        np.fill_diagonal(w, 0)
        velocity = velocity*.75+.25*((w@velocity+velocity)/(1+w.sum(axis=1)))
    omega = 2*7.292115e-5*np.sin(np.deg2rad(z.imag))
    lag = fleet.wind_lag[:, -1].copy()
    forecast = []
    t = end
    for h in range(0,241,3):
        finish = fleet.at+h*HOUR
        dt = finish-t
        mid = t+dt/2
        age = (mid-fleet.at)/DAY
        center = z
        for _ in range(2):
            wind = fleet.wind(mid, center)
            lowpass = wind+(lag-wind)*np.exp(-dt/(12*HOUR))
            speed = geo*field(center)+velocity*np.exp(-age/decay)
            speed += alpha*wind+beta*(lowpass-wind)
            speed += oscillation*np.exp(-1j*omega*(mid-fleet.at)-age/1.6)
            change = speed*dt/1000
            center = advance(z, change/2)
        z = advance(z, change)
        lag = wind+(lag-wind)*np.exp(-dt/(6*HOUR))
        t = finish
        if h and h%48 == 0:
            forecast.append(z)
    return np.stack(forecast, axis=1)


def assemble(past, fleet, z):
    out = {k: np.full(len(LEADS), track.z[-1]) for k, track in past.items()}
    out.update(dict(zip(fleet.names, z)))
    return out
