import csv
import math
from pathlib import Path

import numpy as np

EARTH_KM = 6371.0088
MAX_SPEED = 4.0


def wrap_longitude(value):
    return (np.asarray(value, float) + 180.0) % 360.0 - 180.0


def great_circle_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.deg2rad(x) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def read_cutoff(folder):
    return float((folder / "cutoff.txt").read_text().split()[0])


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def read_targets(folder, cutoff):
    rows = []
    with open(folder / "targets.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            epoch = number(row.get("epoch"))
            lead = (epoch - cutoff) / 86400 if math.isfinite(epoch) else number(row["day"])
            rows.append((row["buoy"], row["day"], min(max(lead, 0.0), 12.0)))
    return rows


def drop_spikes(track):
    keep = np.ones(len(track), bool)
    for _ in range(5):
        index = np.flatnonzero(keep)
        if len(index) < 3:
            break
        t, lat, lon = track[index].T
        speed = great_circle_km(lat[:-1], lon[:-1], lat[1:], lon[1:]) * 1000 / np.maximum(np.diff(t), 60.0)
        fast = speed > MAX_SPEED
        if not fast.any():
            break
        before, after = np.r_[False, fast], np.r_[fast, False]
        bad = before & after
        if not bad.any():
            bad = np.zeros(len(index), bool)
            first = int(np.flatnonzero(fast)[0])
            bad[first if first + 1 <= len(index) - (first + 1) else first + 1] = True
        keep[index[bad]] = False
    return track[keep]


def read_history(folder, cutoff):
    tracks = {}
    with open(folder / "history.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            t, lat, lon = number(row.get("epoch")), number(row.get("latitude")), number(row.get("longitude"))
            if math.isfinite(t + lat + lon) and t <= cutoff and abs(lat) <= 89 and abs(lon) <= 360:
                tracks.setdefault(row["buoy"], []).append((t, lat, float(wrap_longitude(lon))))
    cleaned = {}
    for name in sorted(tracks):
        track = np.array(sorted(tracks[name]), float)
        track = track[np.r_[True, np.diff(track[:, 0]) > 0]]
        cleaned[name] = drop_spikes(track)
    return cleaned


class Field:
    def __init__(self, times, values, lat0, dlat, lon0, dlon):
        order = np.argsort(times, kind="stable")
        self.times = np.asarray(times, float)[order]
        self.values = np.asarray(values)[order]
        if len(self.times) == 1:
            self.times = np.r_[self.times, self.times + 86400.0]
            self.values = np.concatenate([self.values, self.values])
        self.lat0, self.dlat, self.lon0, self.dlon = lat0, dlat, lon0, dlon

    def middle(self):
        rows, columns = self.values.shape[-2:]
        return np.array([self.lat0 + self.dlat * (rows - 1) / 2, self.lon0 + self.dlon * (columns - 1) / 2])

    def corners(self, lat, lon):
        rows, columns = self.values.shape[-2:]
        y = np.clip((lat - self.lat0) / self.dlat, 0, rows - 1.001)
        x = np.clip((lon - self.lon0) / self.dlon, 0, columns - 1.001)
        j, i = y.astype(np.int64), x.astype(np.int64)
        a, b = y - j, x - i
        return j * columns + i, columns, ((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b)

    def at(self, time, lat, lon):
        step = int(np.clip(np.searchsorted(self.times, time, side="right") - 1, 0, len(self.times) - 2))
        weight = float(np.clip((time - self.times[step]) / (self.times[step + 1] - self.times[step]), 0, 1))
        first, columns, corner = self.corners(lat, lon)
        total = 0.0
        for level, share in ((step, 1 - weight), (step + 1, weight)):
            if share > 0:
                flat = self.values[level].reshape(2, -1)
                total = total + share * (corner[0] * flat[:, first] + corner[1] * flat[:, first + 1]
                                         + corner[2] * flat[:, first + columns] + corner[3] * flat[:, first + columns + 1])
        return total[0] + 1j * total[1]

    def along(self, times, lat, lon):
        step = np.clip(np.searchsorted(self.times, times, side="right") - 1, 0, len(self.times) - 2)
        weight = np.clip((times - self.times[step]) / (self.times[step + 1] - self.times[step]), 0, 1)
        first, columns, corner = self.corners(lat, lon)
        flat = self.values.reshape(len(self.times), 2, -1)
        total = 0.0
        for level, share in ((step, 1 - weight), (step + 1, weight)):
            for offset, part in zip((0, 1, columns, columns + 1), corner):
                total = total + share * part * (flat[level, 0, first + offset] + 1j * flat[level, 1, first + offset])
        return total


def read_archives(folder, prefix):
    out = []
    if folder.is_dir():
        for path in sorted(folder.glob(prefix + "*.npz")):
            try:
                with np.load(path) as archive:
                    out.append({key: archive[key] for key in archive.files})
            except Exception:
                continue
    return out


def wind_field(archives):
    latest = {}
    for item in sorted(archives, key=lambda a: int(a["issued"])):
        latest[int(item["valid"])] = np.nan_to_num(item["wind"], nan=0.0, posinf=0.0, neginf=0.0)
    if not latest:
        return None
    times = sorted(latest)
    return Field(times, np.stack([latest[t] for t in times]), 14.0, 0.5, -86.0, 0.5)


def read_forcing(folder):
    gfs = wind_field(read_archives(folder / "forcing" / "wind", "gfs_"))
    gefs = wind_field(read_archives(folder / "forcing" / "wind", "gefs_"))
    if gfs is None and gefs is None:
        gfs = Field([0.0], np.zeros((1, 2, 93, 185)), 14.0, 0.5, -86.0, 0.5)
    snapshots = {}
    for item in read_archives(folder / "forcing" / "sea", "ssh_"):
        height = item["surf_el"].astype(float)
        height[height <= -29999] = np.nan
        if np.isfinite(height).any():
            snapshots[int(item["valid"])] = (height / 1000.0, item["lat"], item["lon"])
    return gfs if gfs is not None else gefs, gefs if gefs is not None else gfs, snapshots


def read_case(folder):
    folder = Path(folder)
    cutoff = read_cutoff(folder)
    return cutoff, read_history(folder, cutoff), read_targets(folder, cutoff), read_forcing(folder)
