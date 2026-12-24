from pathlib import Path

import numpy as np
import pandas as pd

from tracks import CUTOFF, DAY, HOUR, LEADS, TRAIN, PRACTICE, eligible, load_tracks, history, advance, displacement

VALIDATION = ("20210606", "20210609", "20210611", "20211108", "20211110", "20211112")
MATRIX = np.array([[5, 2, 1, 0, 0], [10, 4, 2, 0, 0], [25, 10, 5, 1, 0],
                   [50, 20, 10, 2, 0], [100, 40, 20, 5, 0]])


def points(errors):
    if errors.shape[-1] != 5 or not np.all(np.isfinite(errors)) or np.any(errors < 0):
        raise ValueError("Expected five valid checkpoint errors")
    bands = np.searchsorted([4, 8, 16, 32], errors, side="right")
    return MATRIX[np.arange(5), bands] * np.logical_and.accumulate(errors <= 32, axis=-1)


def distances(a, b):
    lat, other = np.deg2rad(a.imag), np.deg2rad(b.imag)
    h = np.sin((other-lat)/2)**2 + np.cos(lat)*np.cos(other)*np.sin(np.deg2rad(b.real-a.real)/2)**2
    return 2*6371.0088*np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def observe(track, at, end="strict"):
    t, z = track.t, track.z
    j = t.searchsorted(at)
    if j < len(t) and t[j] == at:
        return z[j]
    if j == len(t) and len(t) >= 2 and at-t[-1] <= HOUR:
        if end == "last":
            return z[-1]
        if end == "linear" and t[-1]-t[-2] <= 2*HOUR:
            return z[-1]+(z[-1]-z[-2])*(at-t[-1])/(t[-1]-t[-2])
    if j == 0 or j == len(t) or t[j]-t[j-1] > 6*HOUR:
        return None
    return z[j-1]+(z[j]-z[j-1])*(at-t[j-1])/(t[j]-t[j-1])


def read_submission(path):
    frame = pd.read_csv(path, dtype={"spotterId": str})
    fields = [prefix+suffix for prefix in ["Nov24", "Nov26", "Nov28", "Nov30", "Dec2"] for suffix in ["lat", "lon"]]
    if list(frame.columns) != ["spotterId"]+fields or frame.spotterId.duplicated().any():
        raise ValueError("Invalid ID or column")
    lon = frame[fields[1::2]].to_numpy()
    lat = frame[fields[::2]].to_numpy()
    if not ((0 < lon) & (lon < 360) & (abs(lat) <= 90)).all():
        raise ValueError("Invalid coordinate")
    return dict(zip(frame.spotterId, (lon+180)%360-180 + 1j*lat))


def grade(tracks, predictions, at=CUTOFF, end="strict"):
    if predictions.keys() != tracks.keys():
        raise ValueError("Missing or extra spotter ID")
    rows = []
    for name, track in tracks.items():
        pred = np.asarray(predictions[name])
        if pred.shape != (5,) or not np.isfinite(pred).all() or (abs(pred.imag) > 90).any():
            raise ValueError(name)
        if not eligible(track, at):
            continue
        for d, p in zip(LEADS, pred):
            moment = at+d*DAY
            target = observe(track, moment, end if d == 10 else "strict")
            if target is None:
                break
            source = end if moment > track.t[-1] else "interpolated"
            rows.append((name, d, p.real, p.imag, target.real, target.imag, source))
    table = pd.DataFrame(rows, columns=["spotterId", "day", "forecast_lon", "forecast_lat", "actual_lon", "actual_lat", "source"])
    table["km"] = distances(table.forecast_lon.to_numpy()+1j*table.forecast_lat.to_numpy(),
                            table.actual_lon.to_numpy()+1j*table.actual_lat.to_numpy())
    error = table.pivot(index="spotterId", columns="day", values="km").reindex(columns=LEADS).fillna(1e6)
    awards = pd.DataFrame(points(error.to_numpy()), index=error.index, columns=LEADS)
    table["points"] = awards.stack().reindex(pd.MultiIndex.from_frame(table[["spotterId","day"]])).to_numpy()
    return table


def baselines(past, at, days):
    out = {}
    for key, track in past.items():
        t, z = track.t, track.z
        k = t.searchsorted(t[-1]-days*DAY)
        v = displacement(z[k], z[-1])*DAY/(t[-1]-t[k]) if days and t[-1] > t[k] else 0
        out[key] = advance(z[-1], v*(LEADS+(at-t[-1])/DAY)) if eligible(track, at) else np.full(5, z[-1])
    return out


def windows():
    for month, path in [("202106", PRACTICE), ("202111", TRAIN)]:
        tracks = load_tracks(path)
        for date in VALIDATION:
            if date.startswith(month):
                at = int(pd.Timestamp(date+"T17:00Z").timestamp())
                yield date, at, history(tracks, at), tracks


if __name__ == "__main__":
    rows = []
    for date, at, past, tracks in windows():
        for days in [0, 1, 3, 5]:
            results = grade(tracks, baselines(past, at, days), at, "linear")
            rows.append([date, days, len(results), results.points.sum(), results.km.median()])
    table = pd.DataFrame(rows, columns=["start", "velocity_days", "verified", "points", "median_km"])
    print(table.pivot(index="start", columns="velocity_days", values="points"))
    table.to_csv(Path("results/baselines.csv"), index=False)
