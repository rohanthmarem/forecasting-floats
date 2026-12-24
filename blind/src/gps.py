from dataclasses import dataclass

import numpy as np

from tracks import DAY, HOUR, advance, displacement, eligible


@dataclass(frozen=True)
class GPS:
    width: float = 65.
    days: float = 6.
    background: float = .16
    wind: float = .8
    decay: float = 1.2
    travel: float = 480.
    neighbors: int = 5
    step: int = 6
    regional: float = .1
    blend: float = 1.


def samples(past,at,cfg):
    names = [name for name,tr in past.items() if eligible(tr,at)]
    if any(tr.t[-1] >= at for tr in past.values()):
        raise ValueError("Future position")
    times = np.array([past[k].t[-1] for k in names])[:,None]+np.arange(-12*24,1,cfg.step)*HOUR
    z = np.array([np.interp(t,past[k].t,past[k].z) for k,t in zip(names,times)])
    enabled = (times[:,:-1] >= np.array([past[k].t[0] for k in names])[:,None])
    day = ((times[:,1:]+times[:,:-1])/2-at)/DAY
    velocity = displacement(z[:,:-1],z[:,1:])*(24/cfg.step)
    distance = abs(displacement(z[:,None,-1],z[None,:,-1]))
    nearest = np.argsort(distance,axis=1)[:,:1+cfg.neighbors]
    ids = np.broadcast_to(np.arange(len(names))[:,None],velocity.shape)
    training = []
    for j,subset in enumerate(nearest):
        take = enabled[subset] & ((ids[subset]==j) | (day[subset]>-3.5))
        training.append([(x[subset][take]) for x in (velocity, day, (z[:,1:]+z[:,:-1])/2, ids==j)])
    return names,z[:,-1],(times[:,-1]-at)/DAY,training


def kernel(lag, offset, cfg):
    scaled = abs(lag)*np.sqrt(3.)/cfg.days
    eddy = (1+scaled)*np.exp(-scaled-.5*(abs(offset)/cfg.width)**2)
    weather = cfg.wind*np.exp(-abs(lag)/cfg.decay-.5*(abs(offset-lag*cfg.travel)/550)**2)
    region = cfg.regional*np.exp(-.5*(abs(offset)/650)**2)
    return eddy+weather+region


def gps(past, at, cfg=GPS()):
    names, start, last, data = samples(past,at,cfg)
    rows = []
    for i,(v,day,pos,own) in enumerate(data):
        dt = day[:,None]-day[None,:]
        ds = displacement(pos[None,:],pos[:,None])
        omega = 2*DAY*7.292115e-5*np.sin(np.deg2rad(start[i].imag))
        inertia = .38*np.exp(-abs(dt)/1.5-1j*omega*dt)
        cov = kernel(dt,ds,cfg)+(cfg.background+inertia)*(own[:,None]&own[None,:])
        cov += np.diag(.12+~own*.3)
        coeff = np.linalg.solve(cov,v)
        rows.append((day,pos,coeff,own,np.sum(coeff*own*np.exp(day/1.5+1j*omega*day))*.38,omega))
    n = max(len(day) for day, *_ in rows)
    def pad(row, value=0):
        return np.pad(row,(0,n-len(row)),constant_values=value)
    days,positions,coef,own,amplitude,rate = zip(*rows)
    days,positions,coef,own = (np.stack([pad(x) for x in col]) for col in (days,positions,coef,own))
    base = cfg.background*np.sum(coef*own,axis=1)
    z = start.copy()
    t = last.copy()
    result = []
    for h in range(0,241,6):
        until = h/24
        age = (t+until)/2
        spin = np.array(amplitude)*np.exp(-age/1.5-1j*np.array(rate)*age)
        xy = z
        for _ in range(2):
            delta = displacement(positions,xy[:,None])
            velocity = np.sum(coef*kernel(age[:,None]-days,delta,cfg),axis=1)+spin+base
            change = velocity*(until-t)*cfg.blend
            xy = advance(z,change/2)
        z = advance(z,change)
        t = np.full_like(t,until)
        if h and h%48 == 0:
            result.append(z)
    return names,np.stack(result,axis=1)
