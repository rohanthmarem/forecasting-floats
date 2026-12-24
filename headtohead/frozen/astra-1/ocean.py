import csv
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from tracking import reconstruct

KM = 6371.0088 * np.pi / 180
RAD = np.pi / 180
LEADS = np.arange(2, 11, 2)
DAY = 86400
OMEGA = 2 * np.pi * 1.0027379


def limit(z, bound):
    return z * np.minimum(1, bound / np.maximum(np.abs(z), 1e-10))


def to_xy(loc, ref):
    lat = loc.imag
    lon = loc.real
    return ((lon - ref.real) * np.cos((lat + ref.imag) * (RAD / 2)) + 1j * (lat - ref.imag)) * KM


def to_geo(xy, ref):
    lat = ref.imag + xy.imag / KM
    return ref.real + xy.real / (KM * np.cos((lat + ref.imag) * (RAD / 2))) + 1j * lat


def trajectory(t, ll):
    ref = ll[-1]
    z = to_xy(ll, ref)
    recent = z[t >= -72]
    mobility = np.quantile(abs(recent if len(recent) else z), 0.90)
    dt = np.diff(t)
    unique = np.r_[np.diff(z) != 0, True]
    quant = np.stack([ll.real, ll.imag], -1)
    clock = np.mean(t == np.round(t))
    quality = [len(t), clock, 1 - np.mean(unique), mobility, -t[-1], np.max(dt, initial=0)]
    for s in [1000, 5000, 10000]:
        quality.append(np.mean(abs(quant * s - np.rint(quant * s)) < 0.000001))
    for lag in [1, 2, 4]:
        err = abs(z[2 * lag :] + z[: -2 * lag] - 2 * z[lag:-lag])
        quality.extend(np.quantile(err, [0.25, 0.5, 0.8, 0.95]) if len(err) else [0] * 4)
    if len(z) < 6:
        return np.interp(np.arange(-480, 1), t, z), quality
    for width, threshold in [(11, 16), (7, 7), (5, 2.8)]:
        if len(z) < width + 1:
            continue
        pred = np.interp(np.arange(-480, 1), t, z)
        pred = np.interp(
            t,
            np.arange(-480, 1),
            ndimage.median_filter(pred.real, width, mode="reflect")
            + 1j * ndimage.median_filter(pred.imag, width, mode="reflect"),
        )
        v0 = abs(np.diff(z)) / np.maximum(0.25, np.diff(t))
        edge = np.minimum(np.r_[1000, v0], np.r_[v0, 1000])
        good = (abs(z - pred) < threshold) | (edge < 2.8)
        if good.sum() > 5:
            t = t[good]
            z = z[good]
    if len(t) > 4:
        v = np.diff(z) / np.maximum(0.2, np.diff(t))
        w = (t[:-1] >= t[-1] - 4.1) * np.exp((t[:-1] - t[-2]) / 2.5)
        speed = np.sum(w * limit(v, 5)) / max(1, w.sum())
        if w.sum() == 0:
            speed = limit(v[-1], 3)
        speed = limit(speed, 6)
        if t[-1] < 0:
            z = np.r_[z, z[-1] - speed * max(-5, t[-1])]
            t = np.r_[t, 0.0]
    return np.interp(np.arange(-480, 1), t, z), quality


def load_history(folder):
    folder = Path(folder)
    cutoff = int((folder / "cutoff.txt").read_text())
    tracks = {}
    with (folder / "history.csv").open() as f:
        for row in csv.DictReader(f):
            try:
                epoch = int(row["epoch"])
                latitude = float(row["latitude"])
                longitude = float(row["longitude"])
            except (ValueError, TypeError):
                continue
            if (
                cutoff - 20 * DAY <= epoch < cutoff
                and -90 <= latitude <= 90
                and -360 <= longitude <= 360
            ):
                if abs(longitude) > 180:
                    longitude -= np.copysign(360.0, longitude)
                tracks.setdefault(row["buoy"], []).append((epoch, latitude, longitude))
    for rows in tracks.values():
        rows.sort()
    buoys = sorted(tracks, key=lambda b: (tracks[b][-1][1:], tracks[b]))
    refs = []
    data = []
    meta = []
    uncertainty = []
    for b in buoys:
        t, lat, lon = zip(*tracks[b])
        ll = np.asarray(lon) + 1j * np.asarray(lat)
        refs.append(ll[-1])
        times = (np.asarray(t) - cutoff) / 3600
        x, quality = trajectory(times, ll)
        x, error = reconstruct(times, ll, to_xy(ll, ll[-1]), x)
        uncertainty.append(error)
        data.append(x)
        meta.append(quality)
    ref, xy, info = map(np.asarray, [refs, data, meta])
    season = datetime.fromtimestamp(cutoff, UTC).timetuple().tm_yday * (2 * np.pi / 365.25)
    return SimpleNamespace(
        buoy=np.array(buoys),
        ref=ref,
        xy=xy,
        measurement=np.array(uncertainty),
        info=info,
        t=cutoff,
        season=season,
        lat=ref.imag,
        lon=ref.real,
        freq=2 * OMEGA * np.sin(RAD * ref.imag),
    )


def load_forcing(folder, cutoff):
    folder = Path(folder) / "forcing"

    def read(sub, key, pattern):
        times, fields, valid_files = [], [], []
        for path in sorted((folder / sub).glob(pattern)):
            with np.load(path, allow_pickle=False) as z:
                if not float(z["published"]) <= cutoff:
                    continue
                valid_files.append(path)
                times.append((float(z["valid"]) - cutoff) / 3600)
                fields.append(np.nan_to_num(z[key], copy=False, posinf=0.0, neginf=0.0))
        order = np.argsort(times, kind="stable")
        return np.array(times)[order], np.stack([fields[k] for k in order]), valid_files[0]

    gtime, wind, _ = read("wind", "wind", "gfs*.npz")
    etime, ens, _ = read("wind", "wind", "gefs*.npz")
    wtime, wave, _ = read("waves", "fields", "*.npz")
    _, ssh, sea_file = read("sea", "surf_el", "*.npz")
    utc = datetime.fromtimestamp(cutoff, UTC)
    tidal = (utc.year, utc.month) > (2024, 7)
    with np.load(sea_file, allow_pickle=False) as z:
        slat, slon = z["lat"], z["lon"]
    direction = -(np.sin(RAD * wave[:, 2]) + 1j * np.cos(RAD * wave[:, 2]))
    height = wave[:, 0]
    period = np.maximum(3, wave[:, 1])
    stokes = (np.pi**3 / 9.81) * height**2 / period**3 * direction * 86.4
    return SimpleNamespace(
        gtime=gtime,
        etime=etime,
        wtime=wtime,
        tidal=tidal,
        wind=wind[:, 0] + 1j * wind[:, 1],
        ens=ens[:, 0] + 1j * ens[:, 1],
        wave=height * direction,
        height=height,
        stokes=stokes,
        ssh=ssh,
        slat=slat,
        slon=slon,
    )


def sample(field, *idx):
    pts = np.stack(np.broadcast_arrays(*idx))
    shape = pts.shape[1:]
    if not np.iscomplexobj(field):
        return ndimage.map_coordinates(
            field, pts.reshape(len(idx), -1), order=1, mode="nearest", output=np.float64
        ).reshape(shape)
    return ndimage.map_coordinates(
        field, pts.reshape(len(idx), -1), order=1, mode="nearest", output=np.complex128
    ).reshape(shape)


def weather(field, times, loc, t):
    return sample(
        field, np.interp(t, times, np.arange(len(times))), (loc.imag - 14) * 2, (loc.real + 86) * 2
    )


def sea_indices(f, loc):
    return (loc.imag - f.slat[0]) / np.mean(np.diff(f.slat)), (loc.real - f.slon[0]) / np.mean(
        np.diff(f.slon)
    )


def smooth_ssh(sigma, z):
    wet = z > -10
    support = ndimage.gaussian_filter(wet.astype(float), sigma)
    return ndimage.gaussian_filter(z * wet, sigma) / np.maximum(support, 1e-4)


def currents(f, z):
    lat = f.slat[:, None] * RAD
    scale = 9.81 * DAY / (2 * OMEGA * np.sin(lat)) * 0.0864 / KM
    return scale * (-np.gradient(z, f.slat, axis=0) + 1j * np.gradient(z, f.slon, axis=1) / np.cos(lat))
