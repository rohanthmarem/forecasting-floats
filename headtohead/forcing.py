from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import cache
import os
import re
from tempfile import TemporaryDirectory
import time

import numpy as np
import requests
from scipy.io import netcdf_file

from shared import BLIND, HOUR, PLAN, STORE, clock, cutoff_of
import waves
import wind

ESPC = "https://data.hycom.org/datasets/ESPC-D-V02/data/archive"
CACHE = STORE / "forcing"
SEA_RUNS = PLAN["forcing"]["sea_surface_height"]["runs_before_cutoff_days"]
wind.ROOT = CACHE / "wind"
waves.DEST = CACHE / "waves"
SEA = CACHE / "sea"
HEADER_BYTES = 80000
NORTH_ROWS = slice(2400, 3401, 2)
EAST_COLUMNS = slice(3438, 4500)


def weather_jobs(date):
    at = clock(cutoff_of(date))
    for model, cycle in (("gfs", 12), ("gefs", 6)):
        for lead in range(0, 259 - cycle, 6):
            yield "wind", (model, at.replace(hour=cycle), lead)
    noon = at.replace(hour=12)
    for back in range(1, 31):
        for lead in (0, 3):
            yield "wind", ("gfs", noon - timedelta(hours=6 * back), lead)
    for offset in range(-150, 247, 6):
        yield "waves", (noon + timedelta(hours=min(offset, 0)), max(offset, 0))


def sea_jobs(date):
    noon = clock(cutoff_of(date)).replace(hour=12)
    for back in SEA_RUNS:
        yield "sea", (noon - timedelta(days=back), 21)


def jobs(date):
    return [*weather_jobs(date), *sea_jobs(date)]


def file_name(job):
    kind, args = job
    if kind == "wind":
        return f"wind/{args[0]}_{args[1]:%Y%m%d%H}_{args[2]:03d}.npz"
    if kind == "waves":
        return f"waves/wave_{args[0]:%Y%m%d%H}_{args[1]:03d}.npz"
    return f"sea/ssh_{args[0]:%Y%m%d}_{args[1]:03d}.npz"


def saved(job, date):
    folder = BLIND / "forcing" if date in PLAN["dev"]["revealed_dates"] else CACHE
    return folder / file_name(job)


@cache
def sea_listing(year):
    text = wind.request(f"{ESPC}/{year}/").text
    return {found.group(1): found.group(0) for found in re.finditer(r'[\w.\-]*_(\d{10}_t\d{4})_ssh\.nc', text)}


def sea_address(run, lead):
    name = sea_listing(run.year).get(f"{run:%Y%m%d%H}_t{lead:04d}")
    return f"{ESPC}/{run.year}/{name}" if name else None


def source(job):
    kind, args = job
    if kind == "wind":
        return wind.address(*args)
    if kind == "waves":
        run, lead = args
        return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run:%Y%m%d/%H}/wave/gridded/gfswave.t{run:%H}z.global.0p25.f{lead:03d}.grib2"
    return sea_address(*args)


def published(url):
    for attempt in range(6):
        try:
            answer = requests.head(url, timeout=(15, 60), allow_redirects=True)
            if answer.status_code in (403, 404):
                return None
            answer.raise_for_status()
            return int(parsedate_to_datetime(answer.headers["Last-Modified"]).timestamp())
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(3 * 2**attempt)


def in_time(job, date):
    url = source(job)
    moment = published(url) if url else None
    return moment is not None and moment <= cutoff_of(date)


def all_in_time(date):
    if not all(in_time(job, date) for job in sea_jobs(date)):
        return False
    with ThreadPoolExecutor(max_workers=12) as pool:
        return all(pool.map(lambda job: in_time(job, date), weather_jobs(date)))


def fetch_sea(run, lead):
    path = SEA / f"ssh_{run:%Y%m%d}_{lead:03d}.npz"
    if path.exists():
        return
    url = sea_address(run, lead)
    if url is None:
        raise FileNotFoundError(f"No ocean run for {run:%Y-%m-%d}")
    head = wind.request(url, f"bytes=0-{HEADER_BYTES - 1}")
    size = int(head.headers["Content-Range"].split("/")[-1])
    grid = size - 4251 * 4500 * 2
    first = grid + NORTH_ROWS.start * 9000
    last = grid + NORTH_ROWS.stop * 9000
    rows = wind.request(url, f"bytes={first}-{last - 1}")
    with TemporaryDirectory() as name:
        sparse = os.path.join(name, "ssh.nc")
        with open(sparse, "wb") as file:
            file.truncate(size)
            file.write(head.content)
            file.seek(first)
            file.write(rows.content)
        with netcdf_file(sparse, mmap=False) as data:
            level = data.variables["surf_el"]
            if level.shape != (1, 4251, 4500) or abs(level.scale_factor - .001) > 1e-9 or level._FillValue != -30000 or level.add_offset != 0:
                raise ValueError(f"Unexpected ocean grid in {url}")
            hours, tau = float(data.variables["time"][0]), float(data.variables["tau"][0])
            lat, lon = data.variables["lat"][NORTH_ROWS], data.variables["lon"][EAST_COLUMNS]
            values = level.data[0, NORTH_ROWS, EAST_COLUMNS].astype("int16")
    valid = run + timedelta(hours=lead)
    if tau != lead or datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(hours=hours) != valid:
        raise ValueError(f"Unexpected ocean time in {url}")
    want_lat, want_lon = -80 + np.arange(2400, 3401, 2) * .04, -360 + np.arange(3438, 4500) * .08
    if not (np.allclose(lat, want_lat, atol=2e-3) and np.allclose((lon - want_lon + 180) % 360, 180, atol=2e-3)):
        raise ValueError(f"Unexpected ocean coordinates in {url}")
    if abs(values[values != -30000]).max() > 10000:
        raise ValueError(f"Unexpected sea level in {url}")
    SEA.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp.npz")
    np.savez_compressed(partial, surf_el=values, lat=want_lat, lon=want_lon, issued=int(run.timestamp()), valid=int(valid.timestamp()),
                        published=int(parsedate_to_datetime(rows.headers["Last-Modified"]).timestamp()), url=url)
    partial.replace(path)


def fetch(job):
    kind, args = job
    if kind == "wind":
        wind.retrieve(args)
    elif kind == "waves":
        waves.collect(args)
    else:
        fetch_sea(*args)


def fetch_all(dates):
    for folder in (wind.ROOT, waves.DEST, SEA):
        folder.mkdir(parents=True, exist_ok=True)
    wanted = {file_name(job): job for date in dates for job in jobs(date) if not saved(job, date).exists()}
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch, wanted.values()))
    return len(wanted)


def check(date):
    at = cutoff_of(date)
    for job in jobs(date):
        path = saved(job, date)
        run, lead = job[1][-2:]
        with np.load(path) as data:
            issued, released, valid = (int(data[key]) for key in ("issued", "published", "valid"))
        if not (issued == int(run.timestamp()) <= released <= at and valid == issued + lead * HOUR):
            raise ValueError(f"{path.name} was not available at the cutoff of {date}")
