from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import eccodes as ec
import numpy as np

from wind import STARTS, request

DEST = Path("data/waves")


def decode(message, short_name, run, lead):
    handle = ec.codes_new_from_message(message)
    try:
        attrs = ("shortName", "dataDate", "dataTime", "endStep", "Ni", "Nj",
                 "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees", "jScansPositively")
        actual = tuple(ec.codes_get(handle,k) for k in attrs)
        if actual != (short_name,int(run.strftime("%Y%m%d")),run.hour*100,lead,1440,721,90,0,0):
            raise ValueError(actual)
        sample = ec.codes_get_values(handle).reshape(721,1440)[304:119:-2,np.arange(-344,26,2)%1440]
        return np.where(sample == ec.codes_get(handle,"missingValue"), 0., sample)
    finally:
        ec.codes_release(handle)


def collect(job):
    run, lead = job
    path = DEST / f"wave_{run:%Y%m%d%H}_{lead:03d}.npz"
    if path.exists():
        return
    url = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run:%Y%m%d/%H}/wave/gridded/gfswave.t{run:%H}z.global.0p25.f{lead:03d}.grib2"
    idx = request(url+".idx").text.splitlines()
    start, = [i for i, line in enumerate(idx) if ":HTSGW:surface:" in line]
    block = idx[start:start+4]
    assert [s.split(":")[3] for s in block[:3]] == ["HTSGW","PERPW","DIRPW"]
    a,b,c,d = [int(s.split(":")[1]) for s in block]
    resp = request(url,f"bytes={a}-{d-1}")
    stamp = int(parsedate_to_datetime(resp.headers["Last-Modified"]).timestamp())
    if len(resp.content) != d-a:
        raise ValueError(url)
    values = np.array([decode(resp.content[x-a:y-a],field,run,lead)
                       for x,y,field in zip([a,b,c],[b,c,d],["swh","perpw","dirpw"])])
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, fields=values.astype("float32"), published=stamp, url=url,
                        issued=int(run.timestamp()), valid=int((run+timedelta(hours=lead)).timestamp()))
    temporary.replace(path)


def jobs():
    for day in reversed(STARTS):
        run = datetime.strptime(day,"%Y%m%d").replace(hour=12,tzinfo=timezone.utc)
        for k in range(25,0,-1):
            yield run-timedelta(hours=6*k),0
        for h in range(0,247,6):
            yield run,h


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    requests = list(dict.fromkeys(jobs()))
    with ThreadPoolExecutor(max_workers=5) as pool:
        work = [pool.submit(collect,j) for j in requests]
        for i, (item, job) in enumerate(zip(work, requests),1):
            if item.exception():
                print("failed",job,item.exception(),flush=True)
            if i%50 == 0 or i == len(work):
                print(i,len(requests),flush=True)
        if any(x.exception() for x in work):
            raise SystemExit(1)
