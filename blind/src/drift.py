from dataclasses import dataclass
import numpy as np

from assimilation import covariance
from fields import smooth, wave_field
from tracks import DAY, HOUR, advance, displacement


@dataclass(frozen=True)
class Fit:
    geo: float = .65
    smoothing: float = 3.
    history: int = 1
    scale: float = 45.
    age: float = 4.
    memory: float = .06
    divergent: float = .4
    slip: float = .08
    rotation: float = .8
    noise: float = .32
    spin_age: float = 1.8
    speed: bool = True
    wave: bool = False
    wave_power: float = 3.
    forcing: bool = True
    lag: bool = False
    damping: float = 1.
    direct: complex | None = None
    adapt: float = .2
    align: float = 0.
    memory_scale: float = 1.
    bias: complex = 0.
    step: int = 4
    rate: float = 1.
    extra: float = 0.
    tidal: float = .0
    tide_prediction: float = 0.
    west: float = 0.
    flow_variance: float = 0.
    incompressible: float = 0.


def wind_force(w):
    return w*abs(w) / 10


def features(cfg, w, slab, lag, wave):
    terms = [w]
    if cfg.speed:
        terms.append(w*(abs(w)/10-1))
    if cfg.forcing:
        terms.append(slab)
    if cfg.lag:
        terms.append(lag-w)
    if cfg.wave:
        terms.append(6*wave)
    return np.stack(terms,axis=-1)


def update(cfg, slab, w, dt, omega):
    rate = cfg.damping+1j*omega
    decay = np.exp(-rate*dt)
    return decay*slab + (1-decay)*(6/rate)*wind_force(w)


def asymmetric(lag, offset, cfg):
    distance = offset/cfg.scale
    r = 1.73205*abs(lag)/cfg.age
    return cfg.incompressible*.5*distance**2*(1+r)*np.exp(-r-.5*abs(distance)**2)


def translated(x, age, cfg):
    if not cfg.west:
        return x
    return advance(x,age*cfg.west)


def forced_past(f, cfg, omega, wave_source):
    tm = (f.t[:,1:]+f.t[:,:-1])/2
    xy = (f.z[:,1:]+f.z[:,:-1])/2
    wave = wave_source(tm,xy) if cfg.wave else 0
    slab = np.zeros_like(f.direct[:,0])
    response = np.empty_like(f.direct)
    for i in range(f.direct.shape[1]):
        wind = f.direct[:,i]
        response[:,i] = update(cfg,slab,wind,.5/24,omega)
        slab = update(cfg,slab,wind,1/24,omega)
    return features(cfg,f.direct,response,f.wind_lag,wave), slab


def regress(x, y, cov, cfg):
    prior = np.zeros(x.shape[2],dtype=complex)
    prior[0] = .022-.004j
    if cfg.direct is not None:
        prior[0] = cfg.direct
        return prior
    safe = np.nan_to_num(y)
    full = np.concatenate([x,safe[:,:,None]],axis=2)
    solved = np.linalg.solve(cov,full)
    gram = x.swapaxes(1,2).conj() @ solved
    weight = np.ones(len(y))
    for _ in range(3):
        m = np.sum(gram*weight[:,None,None],axis=0)
        ridge = np.eye(len(prior))*m[0,0].real*.018
        rate = np.linalg.solve(m[:,:-1]+ridge,m[:,-1]+ridge@prior)
        error = safe - x@rate
        deviation = np.einsum('ij,ij->i',error.conj(),solved[:,:,-1]-solved[:,:,:-1]@rate).real
        weight = 1/(1+deviation/np.median(deviation))
    return rate


def fit_motion(f, cfg, field, wave_source):
    xy = (f.z[:,1:]+f.z[:,:-1])/2
    omega = 2*7.292115e-5*np.sin(np.deg2rad(f.z[:,-1].imag))*DAY*cfg.rate
    force, slab = forced_past(f,cfg,omega,wave_source)
    def blocks(x):
        return x.reshape(len(x), -1, cfg.step, *x.shape[2:]).mean(axis=2)
    bg = field(translated(xy,f.recent,cfg))*cfg.geo
    y = blocks(f.velocity-bg-cfg.bias)
    variables = blocks(force)
    pos = blocks(xy)
    day = blocks(f.recent)
    lag = day[:,:,None]-day[:,None,:]
    base = blocks(bg)/.15
    dxy = displacement(pos[:,None,:],pos[:,:,None])+lag*cfg.west
    loss = np.nanmedian(abs(y-variables[:,:,0]*(.022-.004j)),axis=1)
    adj = np.clip((.14/np.maximum(loss,.001))**(2*cfg.adapt),.25,4.)
    spin = np.exp(-abs(lag)/cfg.spin_age-1j*lag*omega[:,None,None])
    tide = np.cos(2*np.pi*lag*24/12.42)
    normalized = variables[:,:,0]/10
    slip = cfg.slip*normalized[:,:,None]*normalized[:,None,:].conj()
    cov = covariance(lag,dxy,cfg)+(cfg.rotation*spin+slip+cfg.tidal*tide)*adj[:,None,None]
    cov += cfg.flow_variance*base[:,:,None]*base[:,None,:].conj()
    cov += np.eye(lag.shape[1])*(cfg.noise*adj[:,None]+1e6*~np.isfinite(y))[:,None,:]
    rate = regress(variables,y,cov,cfg)
    residual = y-variables@rate
    if cfg.incompressible:
        other = asymmetric(lag, dxy, cfg)
        coupled = np.concatenate([np.concatenate([cov,other],axis=2),
                                  np.concatenate([other.conj(),cov.conj()],axis=2)],axis=1)
        full = np.concatenate([residual,residual.conj()],axis=1)
        coef = np.linalg.solve(coupled, np.nan_to_num(full)[...,None])[:,:len(day[0]),0]
    else:
        coef = np.linalg.solve(cov, np.nan_to_num(residual)[...,None])[:,:,0]
    spin0 = cfg.rotation*adj*np.sum(np.exp(day/cfg.spin_age+1j*omega[:,None]*day)*coef,axis=1)
    deviation = cfg.slip*adj*np.sum(normalized.conj()*coef,axis=1)/10
    flow = cfg.flow_variance*np.sum(base.conj()*coef,axis=1)/.15
    return pos, day, omega, coef, rate, slab, spin0, deviation, adj, flow


def drift(f, cfg=Fit(), field=None, diagnostics=None):
    field = field or smooth(f.at,cfg.smoothing,cfg.history)
    wave_source = wave_field(f.at,cfg.wave_power) if cfg.wave else None
    pos, day, omega, coef, rate, slab, spin0, deviation, adj, flow = fit_motion(f,cfg,field,wave_source)
    if diagnostics is not None:
        diagnostics["rate"] = rate
    z = f.z[:,-1].copy()
    t = f.t[:,-1].copy()
    lag = f.wind_lag[:,-1].copy()
    outputs = []
    for h in range(0,241,3):
        until = f.at+h*HOUR
        dt = (until-t)/DAY
        mid = (t+until)/2
        age = (mid-f.at)/DAY
        since = age[:,None]-day
        spin = spin0*np.exp(-age/cfg.spin_age-1j*omega*age)
        if cfg.tide_prediction:
            spin += cfg.tide_prediction*cfg.tidal*adj*np.sum(coef*np.cos(2*np.pi*since*24/12.42),axis=1)
        x = z
        for _ in range(2):
            current = field(translated(x,age,cfg))
            offset = displacement(pos,x[:,None])+since*(cfg.west-cfg.align*current[:,None]*86.4)
            adjustment = np.sum(coef*covariance(since,offset,cfg),axis=1)*cfg.memory_scale
            if cfg.incompressible:
                adjustment += np.sum(coef.conj()*asymmetric(since,offset,cfg),axis=1)*cfg.memory_scale
            wind = f.wind(mid,x)
            wave = wave_source(mid,x) if cfg.wave else 0
            center = update(cfg,slab,wind,dt/2,omega)
            low = wind+(lag-wind)*np.exp(-dt*2)
            force = features(cfg,wind,center,low,wave)@rate+wind*deviation
            speed = current*cfg.geo*(1+flow)+adjustment+spin+force+cfg.bias+cfg.extra*wind
            change = speed*dt*86.4
            x = advance(z,change/2)
        z = advance(z,change)
        slab = update(cfg,slab,wind,dt,omega)
        lag = wind+(lag-wind)*np.exp(-dt*4)
        t = np.full_like(t,until)
        if h and h%48 == 0:
            outputs.append(z)
    return np.stack(outputs,axis=1)
