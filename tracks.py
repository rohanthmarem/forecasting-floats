from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HOUR = 3600
DAY = HOUR * 24
KM = np.pi * 6371.0088 / 180
LEADS = np.arange(2, 11, 2)
CUTOFF = int(pd.Timestamp("2021-11-22 17:00Z").timestamp())
PRACTICE = "data/challenge-30-days-sofar-20210530-atlantic-sample.xlsx"
TRAIN = "data/training.csv"


@dataclass(frozen=True)
class Track:
    t: np.ndarray
    z: np.ndarray

    def before(self, at):
        end = self.t.searchsorted(at)
        return Track(self.t[:end].copy(), self.z[:end].copy())


def load_tracks(path):
    if Path(path).suffix == ".xlsx":
        raw = pd.read_excel(path, engine="calamine")
        raw.columns = [name.split(" [")[0] for name in raw.columns]
        raw = raw.rename(columns={"spotId": "spotterId", "epoch": "epoch [s]"})
    else:
        raw = pd.read_csv(path)
    if not (pd.to_datetime(raw.timestamp, utc=True) == pd.to_datetime(raw["epoch [s]"], unit="s", utc=True)).all():
        raise ValueError("Disagreeing timestamps")
    raw = raw[["spotterId", "epoch [s]", "longitude", "latitude"]].drop_duplicates()
    tracks = {}
    for key, group in raw.sort_values("epoch [s]").groupby("spotterId"):
        t = group["epoch [s]"].to_numpy(dtype=np.int64)
        z = (group.longitude.to_numpy()+180) % 360 - 180 + 1j*group.latitude.to_numpy()
        if not np.isfinite(z).all() or np.any(np.diff(t) <= 0) or np.any(abs(z.imag) > 90):
            raise ValueError(key)
        tracks[str(key)] = Track(t, z)
    return tracks


def history(tracks, at):
    return {k: tr.before(at) for k, tr in tracks.items() if tr.t[0] < at}


def eligible(track, at):
    counts = np.diff(track.t.searchsorted(at + DAY*np.arange(-4, 1)))
    return bool(np.all(counts >= 12))


def displacement(z1, z2):
    diff = z2-z1
    return KM*(diff.real*np.cos(np.deg2rad((z1.imag+z2.imag)/2)) + 1j*diff.imag)


def advance(z, km):
    return z + (km.real/np.cos(np.deg2rad(z.imag+km.imag/(2*KM)))+1j*km.imag)/KM


def submit(predictions, path):
    output = {"spotterId": list(predictions)}
    xy = np.array(list(predictions.values()))
    for i, name in enumerate(["Nov24", "Nov26", "Nov28", "Nov30", "Dec2"]):
        output[name+"lat"] = xy[:, i].imag
        output[name+"lon"] = xy[:, i].real % 360
    pd.DataFrame(output).to_csv(path, index=False, float_format="%.5f")
