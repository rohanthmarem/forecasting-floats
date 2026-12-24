import json
from pathlib import Path

import numpy as np
import pandas as pd

from dynamics import evolve_sea
from engine import SCALES, SNAPSHOT_WEIGHTS, bilinear, rough_at
from ocean import blur_km, geostrophic
from tracks import KM, OMEGA, smooth_track

HERE = Path(__file__).resolve().parent
HOURS = np.arange(-180, 253, 3.0)
HIST = np.arange(-456, 1)
SEA_LAT = 16 + 0.08 * np.arange(501)
SEA_LON = -84.96 + 0.08 * np.arange(1062)
WIND_SHAPE = (2, 93, 185)
TIDAL_AFTER = 1722470400


def read_stack(folder, pattern, key, shape, cutoff):
    found = {}
    for path in sorted(Path(folder).glob(pattern)):
        try:
            with np.load(path) as archive:
                field = np.asarray(archive[key], dtype=np.float32)
                valid, issued = int(archive["valid"]), int(archive["issued"])
        except Exception:
            continue
        if field.shape != shape or not np.isfinite(field).all():
            continue
        if valid not in found or issued > found[valid][0]:
            found[valid] = (issued, field)
    times = sorted(found)
    return np.array([(t - cutoff) / 3600 for t in times], dtype=float), [found[t][1] for t in times]


def on_hours(times, fields):
    if not len(times):
        return None
    if len(times) == 1:
        return np.repeat(np.asarray(fields[0])[None], len(HOURS), 0)
    stack = np.stack(fields)
    j = np.clip(np.searchsorted(times, HOURS) - 1, 0, len(times) - 2)
    w = np.clip((HOURS - times[j]) / (times[j + 1] - times[j]), 0, 1)[:, None, None, None].astype(np.float32)
    return ((1 - w) * stack[j] + w * stack[j + 1]).astype(np.float32)


def read_winds(folder, cutoff):
    gfs = on_hours(*read_stack(folder, "gfs_*.npz", "wind", WIND_SHAPE, cutoff))
    gefs = on_hours(*read_stack(folder, "gefs_*.npz", "wind", WIND_SHAPE, cutoff))
    if gfs is None and gefs is None:
        gfs = gefs = np.zeros((len(HOURS), *WIND_SHAPE), np.float32)
    gfs = gefs if gfs is None else gfs
    gefs = gfs.copy() if gefs is None else gefs
    gefs[HOURS < 0] = gfs[HOURS < 0]
    gefs[0] = gefs.mean(0)
    return gfs, gefs


def read_sea(folder, cutoff):
    rows = []
    for path in sorted(Path(folder).glob("ssh_*.npz")):
        try:
            with np.load(path) as archive:
                height = archive["surf_el"].astype(np.float32)
                valid = (int(archive["valid"]) - cutoff) / 3600
        except Exception:
            continue
        if height.shape != (len(SEA_LAT), len(SEA_LON)) or not -240 < valid <= 48:
            continue
        height[height <= -29000] = np.nan
        rows.append((valid, height / 1000))
    rows.sort(key=lambda r: r[0])
    return rows[-3:]


def reference_height():
    with np.load(HERE / "reference.npz") as archive:
        height = archive["height"].astype(np.float32)
    height[height <= -29000] = np.nan
    return height / 1000


def prepare_sea(rows, cutoff, detide_km=250):
    if not rows:
        rows = [(-8.0, np.zeros((len(SEA_LAT), len(SEA_LON)), np.float32))]
    heights = [height for _, height in rows]
    if cutoff > TIDAL_AFTER:
        reference = reference_height()
        heights = [height - blur_km(height - reference, SEA_LAT, detide_km) for height in heights]
    weights = np.array(SNAPSHOT_WEIGHTS[-len(rows) :])
    weights = weights / weights.sum()
    height = sum(w * h for w, h in zip(weights, heights))
    sea_t = float(sum(w * valid for w, (valid, _) in zip(weights, rows)))
    sea = np.stack([geostrophic(blur_km(height, SEA_LAT, km), SEA_LAT) for km in SCALES])
    power = (sea[0] ** 2).sum(0).astype(float)
    power[power == 0] = np.nan
    rough = np.sqrt(np.nan_to_num(blur_km(power, SEA_LAT, 120))).clip(0, 0.8)
    flow_t, flow, eta, wet = evolve_sea(height, SEA_LAT, sea_t)
    return dict(sea=sea, sea_t=sea_t, rough=rough, flow=flow, flow_t=flow_t, eta=eta, wet=wet)


def distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def read_tracks(folder):
    table = pd.read_csv(Path(folder) / "history.csv", dtype={"buoy": str, "latitude": str})
    table["digits"] = table["latitude"].str.strip().str.partition(".")[2].str.len().fillna(0)
    for column in ("epoch", "latitude", "longitude"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table[np.isfinite(table[["epoch", "latitude", "longitude"]]).all(axis=1)]
    table = table.sort_values(["buoy", "epoch"], kind="stable").drop_duplicates(["buoy", "epoch"], keep="last")
    return {name: part[["epoch", "latitude", "longitude", "digits"]].to_numpy(float) for name, part in table.groupby("buoy")}


def anchored(track):
    lat, lon = np.median(track[:, 1]), np.median(track[:, 2])
    away = distance(track[:, 1], track[:, 2], lat, lon)
    return bool(np.median(away) < 1.5 and np.mean(away < 4) > 0.85)


def felt_wind(gfs, hlat, hlon, respond):
    seen = np.flatnonzero(HIST >= HOURS[1])
    place = (HIST[seen] - HOURS[0]) / (HOURS[1] - HOURS[0])
    first = np.minimum(place.astype(int), len(HOURS) - 2)
    share = place - first
    wind = np.empty(len(seen), complex)
    for n, (j, w, lat, lon) in enumerate(zip(first, share, hlat[seen], hlon[seen])):
        y, x = (lat - 14.0) / 0.5, (lon + 86.0) / 0.5
        u0, v0 = bilinear(gfs[j], y, x)
        u1, v1 = bilinear(gfs[j + 1], y, x)
        wind[n] = (1 - w) * (u0 + 1j * v0) + w * (u1 + 1j * v1)
    series = np.full(481, wind.mean(), complex)
    series[-len(seen) :] = wind
    return respond(series)[-len(HIST) :]


def describe_track(track, cutoff, gfs):
    epoch, lat, lon, digits = track.T
    recent = epoch >= cutoff - 72 * 3600
    mobility = float(np.quantile(distance(lat[recent], lon[recent], lat[-1], lon[-1]), 0.9)) if recent.any() else 0.0
    hlat, hlon, slow, fast, noise, respond = smooth_track(epoch, lat, lon, cutoff, window=480)
    keep = slice(len(hlat) - len(HIST), None)
    hlat, hlon, slow, fast = hlat[keep], hlon[keep], slow[keep], fast[keep]
    wind = felt_wind(gfs, hlat, hlon, respond)
    spin = 2 * OMEGA * np.sin(np.radians(hlat[-1]))
    swing = fast[-1] / (-1j * spin) / 1000 if abs(spin) > 1e-5 else 0
    start_lat = hlat[-1] - swing.imag / KM
    start_lon = hlon[-1] - swing.real / KM / np.cos(np.radians(hlat[-1]))
    return dict(hlat=hlat, hlon=hlon, felt=wind, vs=slow, vo=fast, noise=noise, start_lat=start_lat, start_lon=start_lon, last_lat=lat[-1], last_lon=lon[-1],
                mid_lat=np.median(lat), mid_lon=np.median(lon), mobility=mobility, still=mobility <= 1, anchored=anchored(track), digits=digits.max(), age=(cutoff - epoch[0]) / 86400)


def running_mean(values, width):
    ones = np.ones(width) / width
    return np.convolve(values, ones, "same") / np.convolve(np.ones(len(values)), ones, "same")


def drogue_logit(case):
    fitted = json.loads((HERE / "drogue.json").read_text())
    B = len(case["hlat"])
    size = lambda z: np.log(np.sqrt((np.abs(z) ** 2).mean()) + 0.008)
    early = slice(6, len(HIST) - 170)
    precise = case["digits"] >= 5
    if precise.mean() > 0.45:
        precise = np.zeros(B, bool)
    table = np.zeros((B, len(fitted["names"])))
    for b in range(B):
        speed, lat, lon = case["vs"][b, early], case["hlat"][b, early][::24], case["hlon"][b, early][::24]
        rough = np.mean([rough_at(case["rough"], y, x) for y, x in zip(lat, lon)])
        table[b] = float(precise[b]), size(speed - running_mean(speed, 96)), np.log(case["noise"][b]), np.log(0.03 + rough), size(speed)
    scaled = np.clip((table - fitted["mean"]) / fitted["scale"], -4, 4)
    scaled[case["age"] < 14, 1:] = 0
    return fitted["base"] + scaled @ np.array(fitted["weight"])


def gather_tracks(tracks, names, cutoff, gfs):
    rows = {}
    for name in names:
        try:
            row = describe_track(tracks[name], cutoff, gfs)
        except Exception:
            continue
        if all(np.isfinite(value).all() for value in row.values()):
            rows[name] = row
    fields = next(iter(rows.values()))
    return list(rows), {key: np.array([row[key] for row in rows.values()]) for key in fields}


def load_case(folder, names=None):
    folder = Path(folder)
    cutoff = int((folder / "cutoff.txt").read_text().split()[0])
    tracks = read_tracks(folder)
    names = [name for name in (names or sorted(tracks)) if name in tracks]
    gfs, gefs = read_winds(folder / "forcing" / "wind", cutoff)
    names, case = gather_tracks(tracks, names, cutoff, gfs)
    case["moving"] = ~(case["still"] | case["anchored"])
    case["names"] = np.array(names)
    case["cutoff"] = cutoff
    case["hist"] = HIST
    case["hrs"] = HOURS
    case["gfs"], case["gefs"] = gfs, gefs
    case.update(prepare_sea(read_sea(folder / "forcing" / "sea", cutoff), cutoff))
    case["logit"] = drogue_logit(case)
    return case
