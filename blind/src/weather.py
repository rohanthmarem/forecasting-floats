from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from tracks import HOUR, DAY, CUTOFF


@dataclass
class Wind:
    times: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def __call__(self, t, z):
        t, z = np.broadcast_arrays(t, z)
        if np.min(t) < self.times[0] or np.max(t) > self.times[-1]:
            raise ValueError("Outside weather forecast")
        time_index = np.interp(t.ravel(), self.times, np.arange(len(self.times)))
        coords = np.array([time_index, 2*(z.imag.ravel()-14), 2*(z.real.ravel()+86)])
        u, v = [map_coordinates(x, coords, order=1, mode="nearest") for x in (self.u, self.v)]
        return (u+1j*v).astype(complex).reshape(z.shape)


def wind_files(at, model):
    if at > CUTOFF:
        raise ValueError("After event")
    date = pd.Timestamp(at, unit="s", tz="UTC")
    if date.hour != 17:
        raise ValueError("Expected 17:00 UTC")
    start = (pd.Timestamp("2021-11-02 00:00Z") if date.month == 11 else pd.Timestamp("2021-05-29 00:00Z"))
    cycle = 12 if model == "gfs" else 6
    issuance = date.normalize()+pd.Timedelta(hours=cycle)
    when = start
    while when < issuance:
        cycle_time = when.floor("6h")
        yield f"gfs_{cycle_time:%Y%m%d%H}_{when.hour%6:03d}.npz"
        when += pd.Timedelta(hours=3)
    for lead in range(0, 259-cycle, 6):
        yield f"{model}_{issuance:%Y%m%d%H}_{lead:03d}.npz"


def load_wind(at, model):
    ts = []
    speeds = []
    for name in wind_files(at, model):
        with np.load(Path("data/wind")/name) as f:
            if int(f["issued"]) > at or int(f["published"]) > at:
                raise ValueError(f"{name} unavailable at cutoff")
            ts.append(int(f["valid"]))
            speeds.append(f["wind"])
    if min(np.diff(ts)) <= 0 or ts[-1] < at + 10*DAY:
        raise ValueError("Invalid weather sequence")
    return Wind(np.array(ts), *np.stack(speeds, axis=1))


def blend_winds(at, weight=.6):
    gfs = load_wind(at, "gfs")
    gefs = load_wind(at, "gefs")
    times = np.intersect1d(gfs.times, gefs.times)
    index = np.searchsorted(gefs.times, times)
    if (gefs.times[index] != times).any():
        raise ValueError("Forecast cycles do not align")
    return Wind(times, *(a[np.searchsorted(gfs.times, times)]*(1-weight) + b[index]*weight for a, b in ((gfs.u, gefs.u), (gfs.v, gefs.v))))
