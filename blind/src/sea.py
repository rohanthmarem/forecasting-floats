from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
from wind import STARTS, request

DEST = Path("data/sea")
BASE = "https://data.hycom.org/datasets/GLBy0.08/expt_93.0/data/hindcasts/2021"
ORIGIN = datetime(2000, 1, 1, tzinfo=timezone.utc)
ROW_BYTES = 4500*2
GRID_BYTES = 4251*ROW_BYTES


def collect(job):
    run, lead, field = job
    file = DEST / f"{field}_{run:%Y%m%d}_{lead:03d}.npz"
    if file.exists():
        return file
    name = "glby" if field == "ssh" else "GLBy0.08"
    url = f"{BASE}/hycom_{name}_930_{run:%Y%m%d%H}_t{lead:03d}_{field}.nc"
    resp = request(url, "bytes=0-81919")
    header = resp.content
    size = int(resp.headers["Content-Range"].split("/")[-1])
    timestamp = int(parsedate_to_datetime(resp.headers["Last-Modified"]).timestamp())
    n_fields = 1 if field == "ssh" else 10
    start = size-n_fields*GRID_BYTES
    hours, tau = np.frombuffer(header, dtype=">f8", count=2, offset=start-16)
    if header[:4] != b"CDF\x01" or tau != lead or ORIGIN+timedelta(hours=float(hours)) != run+timedelta(hours=lead):
        raise ValueError(f"Bad forecast time {url}")
    lat = -80+np.arange(2400, 3401, 2)*.04
    lon = -360+np.arange(3438, 4500)*.08
    fields = {}
    for key, position in ([("surf_el", 0)] if field == "ssh" else [("ssu", 2), ("ssv", 3)]):
        offset = start + position*GRID_BYTES
        if key.encode()+b"\x00" not in header or offset.to_bytes(4, "big") not in header[:4096]:
            raise ValueError(f"Bad offset {url}")
        begin, end = offset+2400*ROW_BYTES, offset+3401*ROW_BYTES
        raw = request(url, f"bytes={begin}-{end-1}")
        if raw.headers["Content-Range"] != f"bytes {begin}-{end-1}/{size}":
            raise ValueError("Unexpected range")
        values = np.frombuffer(raw.content, ">i2").reshape(-1,4500)[::2,3438:].astype("int16")
        if values.shape != (501, 1062) or np.max(abs(values[values != -30000])) > 10000:
            raise ValueError(f"Bad values {url}")
        fields[key] = values
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **fields, lat=lat, lon=lon, issued=int(run.timestamp()), published=timestamp,
                        valid=int(run.timestamp())+lead*3600, url=url)
    tmp.replace(file)
    return file


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    field = sys.argv[1] if len(sys.argv) > 1 else "ssh"
    jobs = []
    for date in reversed(STARTS):
        base = datetime.strptime(date, "%Y%m%d").replace(hour=12, tzinfo=timezone.utc)
        if field == "ssh":
            jobs.extend((base-timedelta(days=d), 21, field) for d in [1,2,3,4,5,6,7])
        else:
            jobs.extend((base-timedelta(days=1), h, field) for h in (0,6,12,18))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item in pool.map(collect, dict.fromkeys(jobs)):
            print(item, flush=True)
