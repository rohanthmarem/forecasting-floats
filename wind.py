from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
import time

import eccodes as ec
import numpy as np
import requests

ROOT = Path("data/wind")
STARTS = ("20210606", "20210607", "20210608", "20210609", "20210610", "20210611",
          "20211108", "20211109", "20211110", "20211111", "20211112", "20211122")
SESSIONS = local()


def address(model, run, lead):
    day = run.strftime("%Y%m%d/%H")
    if model == "gefs":
        return f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{day}/atmos/pgrb2ap5/geavg.t{run:%H}z.pgrb2a.0p50.f{lead:03d}"
    if model == "gfs":
        return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{day}/atmos/gfs.t{run:%H}z.pgrb2.0p50.f{lead:03d}"
    raise ValueError(model)


def request(url, span=None):
    if not hasattr(SESSIONS, "client"):
        SESSIONS.client = requests.Session()
    for attempt in range(5):
        try:
            response = SESSIONS.client.get(url, timeout=30, headers={"Range": span} if span else {})
            response.raise_for_status()
            if span and response.status_code != 206:
                raise ValueError("Missing HTTP byte range")
            return response
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def decode(message, name, run, lead):
    g = ec.codes_new_from_message(message)
    try:
        keys = ("shortName", "dataDate", "dataTime", "endStep", "Ni", "Nj",
                "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees", "jScansPositively")
        metadata = tuple(ec.codes_get(g, k) for k in keys)
        if metadata != (name, int(run.strftime("%Y%m%d")), run.hour*100, lead, 720, 361, 90, 0, 0):
            raise ValueError(metadata)
        grid = ec.codes_get_values(g).reshape(361, 720)
        region = grid[152:59:-1, np.arange(-172, 13) % 720]
        if not np.all(np.abs(region) < 120):
            raise ValueError("Invalid wind field")
        return region.astype("float32")
    finally:
        ec.codes_release(g)


def retrieve(task):
    model, run, lead = task
    out = ROOT / f"{model}_{run:%Y%m%d%H}_{lead:03d}.npz"
    if out.exists():
        return
    url = address(model, run, lead)
    lines = request(url + ".idx").text.splitlines()
    start, = [i for i, line in enumerate(lines) if ":UGRD:10 m above ground:" in line]
    if ":VGRD:10 m above ground:" not in lines[start+1]:
        raise ValueError(url)
    left, mid, right = [int(line.split(":")[1]) for line in lines[start:start+3]]
    response = request(url, f"bytes={left}-{right-1}")
    raw = response.content
    if len(raw) != right-left or not raw.endswith(b"7777"):
        raise ValueError(url)
    published = parsedate_to_datetime(response.headers["Last-Modified"])
    wind = np.stack([decode(raw[:mid-left], "10u", run, lead), decode(raw[mid-left:], "10v", run, lead)])
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, wind=wind, issued=int(run.timestamp()), valid=int((run+timedelta(hours=lead)).timestamp()),
                        published=int(published.timestamp()), url=url)
    tmp.replace(out)


def schedule():
    for ref in STARTS:
        date = datetime.strptime(ref, "%Y%m%d").replace(tzinfo=timezone.utc)
        for model, cycle in [("gefs", 6), ("gfs", 12)]:
            for lead in range(0, 259-cycle, 6):
                yield model, date.replace(hour=cycle), lead
    for day, count in [("20210529", 24), ("20211102", 21)]:
        start = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
        for i in range(count*4):
            run = start+timedelta(hours=i*6)
            if run.day == 22 and run.hour > 12:
                continue
            yield "gfs", run, 0
            yield "gfs", run, 3


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    jobs = list(dict.fromkeys(schedule()))
    failures = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = [pool.submit(retrieve, task) for task in jobs]
        for i, (job, item) in enumerate(zip(jobs, pending), 1):
            if item.exception():
                failures.append(job)
                print("failed", job, item.exception(), flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}, {len(failures)} failures", flush=True)
    if failures:
        raise SystemExit(1)
