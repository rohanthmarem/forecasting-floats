from dataclasses import dataclass

import numpy as np

from current import estimate_wind, geostrophy, mean
from tracks import advance, displacement, HOUR, DAY


@dataclass(frozen=True)
class Settings:
    geo: float = .65
    smoothing: float = 3.
    scale: float = 60.
    age: float = 5.
    memory: float = .08
    rotation: float = .7
    noise: float = .2
    slip: float = .2
    local: float = 0.
    adaptive: bool = False
    lagged: bool = False
    wind: complex | None = None
    divergent: float = 0.
    advect: float = 0.
    step: int = 4
    inertial_rate: float = 1.


def covariance(lag, distance, cfg):
    r = np.abs(lag)*1.73205/cfg.age
    d2 = (abs(distance)/cfg.scale)**2
    return (1+r)*np.exp(-r-.5*d2)*(1-cfg.divergent*d2/2)+cfg.memory


def fit(fleet, background, cfg):
    center = (fleet.z[:, :-1]+fleet.z[:, 1:])/2
    geo = background(center)*cfg.geo
    a, b = estimate_wind(fleet, geo, cfg.local, cfg.lagged) if cfg.wind is None else (cfg.wind,0.)
    force = fleet.direct*np.asarray(a)[...,None]+(fleet.wind_lag-fleet.direct)*np.asarray(b)[...,None]
    innovation = fleet.velocity-geo-force
    def blocks(x):
        return x.reshape(len(x), -1, cfg.step).mean(axis=-1)
    residual = blocks(innovation)
    pos = blocks(center)
    wind = blocks(fleet.direct)/10
    day = blocks(fleet.recent)
    omega = 2*7.292115e-5*np.sin(np.deg2rad(pos[:,-1].imag))*DAY*cfg.inertial_rate
    lag = day[:,:,None]-day[:,None,:]
    distance = displacement(pos[:,:,None],pos[:,None,:])
    slow = covariance(lag, distance, cfg).astype(complex)
    spin = cfg.rotation*np.exp(-abs(lag)/1.25 - 1j*lag*omega[:,None,None])
    slip = cfg.slip*wind[:,:,None]*wind[:,None,:].conj()
    if cfg.adaptive:
        typical = np.nanmedian(abs(residual),axis=1)
        adjust = np.clip((.16/typical)**2,.2,3.)
    else:
        adjust = np.ones(len(residual))
    variance = cfg.noise*adjust[:,None] + 1e5*~np.isfinite(residual)
    kernel = slow + (spin + slip)*adjust[:,None,None] + variance[:,None,:]*np.eye(residual.shape[1])
    coef = np.linalg.solve(kernel, np.nan_to_num(residual)[...,None])[...,0]
    spin_amp = cfg.rotation*adjust*np.sum(np.exp(day/1.25+1j*omega[:,None]*day)*coef,axis=1)
    slip_rate = cfg.slip*adjust*np.sum(wind.conj()*coef,axis=1)/10
    return pos, day, omega, coef, spin_amp, a+slip_rate, b


def solve(fleet, cfg=Settings(), background=None):
    if background is None:
        background = geostrophy(fleet.at, cfg.smoothing)
    past, day, omega, coef, spin_amp, a, b = fit(fleet,background,cfg)
    z = fleet.z[:,-1].copy()
    t = fleet.t[:,-1].copy()
    low = fleet.wind_lag[:,-1].copy()
    output = []
    for h in range(0,241,3):
        finish = fleet.at+h*HOUR
        dt = finish-t
        mid = t+dt/2
        age = (mid-fleet.at)/DAY
        lag = age[:,None]-day
        spin = spin_amp*np.exp(-age/1.25-1j*omega*age)
        location = z
        for _ in range(2):
            distance = displacement(past,location[:,None])
            correction = np.sum(coef*covariance(lag,distance,cfg),axis=1)
            w = fleet.wind(mid,location)
            slow = background(advance(location, age*cfg.advect))
            drift = a*w+b*(low-w)*np.exp(-dt/(12*HOUR))
            change = (slow*cfg.geo+correction+spin+drift)*dt/1000
            location = advance(z,change/2)
        z = advance(z,change)
        low = w+(low-w)*np.exp(-dt/(6*HOUR))
        t = np.full_like(t, finish)
        if h and h%48 == 0:
            output.append(z)
    return np.stack(output, axis=1)
