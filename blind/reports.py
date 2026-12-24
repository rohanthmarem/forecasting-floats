from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import io
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from protocol import HISTORY, RULES, DATES, DAY, HOUR, epoch, utc, sha, write_json

PICK = RULES["selection"]
COLUMNS=["platform_code","time","latitude","longitude"]


def address(left,right):
    w,e,s,n=PICK["query_box_lonlat"]
    return (RULES["source"]+"?"+",".join(COLUMNS)+'&platform_type=%22DRIFTING%20BUOYS%22'
            +f"&time%3E={utc(left)}&time%3C{utc(right)}&latitude%3E={s}&latitude%3C={n}&longitude%3E={w}&longitude%3C={e}")


def decode(raw,left,right):
    table=pd.read_csv(io.BytesIO(raw),skiprows=[1],dtype={"platform_code":str})
    if list(table.columns)!=COLUMNS or table.empty:
        raise ValueError("Unexpected NOAA columns or empty clock range")
    t=pd.to_datetime(table.time,utc=True).dt.as_unit("s").astype("int64")
    if (t<left).any() or (t>=right).any() or t.isna().any():
        raise ValueError("Server response outside requested interval")
    table["epoch [s]"]=t
    table=table.rename(columns={"platform_code":"spotterId","time":"timestamp"})
    return table


def load_block(dest,left,right):
    url=address(left,right)
    dest.mkdir(exist_ok=True,parents=True)
    name=dest/f"{left}-{right}.csv.gz"
    record=name.with_suffix(".json")
    if not name.exists():
        for i in range(4):
            try:
                response=requests.get(url,timeout=(15,100))
                response.raise_for_status()
                raw=response.content
                table=decode(raw,left,right)
                payload=gzip.compress(raw,mtime=0)
                temp=name.with_suffix(".tmp")
                temp.write_bytes(payload)
                write_json(record,{"from":utc(left),"before":utc(right),"url":url,"raw_sha256":hashlib.sha256(raw).hexdigest(),
                                   "retrieved":utc(time.time()),"server_date":response.headers.get("Date"),"n":len(table)})
                temp.replace(name)
                break
            except requests.RequestException:
                if i==3:
                    raise
                time.sleep(2**i)
    import json
    meta=json.loads(record.read_text())
    raw=gzip.decompress(name.read_bytes())
    if url!=meta["url"] or hashlib.sha256(raw).hexdigest()!=meta["raw_sha256"]:
        raise ValueError(name)
    return decode(raw,left,right)


def merge(frames):
    table=pd.concat(frames,ignore_index=True).dropna(subset=["spotterId","latitude","longitude"])
    grouped=table.groupby(["spotterId","epoch [s]"],as_index=False)[["latitude","longitude"]].median()
    grouped["timestamp"]=pd.to_datetime(grouped["epoch [s]"],unit="s",utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return grouped[["spotterId","timestamp","epoch [s]","latitude","longitude"]]


def names_and_history(table,date):
    when=epoch(date)
    if not ((table["epoch [s]"]>=when-20*DAY)&(table["epoch [s]"]<when)).all():
        raise ValueError("Only the preceding 20 days can determine eligibility")
    w,e,s,n=PICK["latest_box_lonlat"]
    roster=[]
    for key,part in table.groupby("spotterId"):
        t=part["epoch [s]"].to_numpy()
        if not np.all(t[1:]>t[:-1]):
            raise ValueError(key)
        lat=part.latitude.to_numpy()
        lon=part.longitude.to_numpy()
        if not (w<=lon[-1]<=e and s<=lat[-1]<=n):
            continue
        if t[-1]-t[0]<PICK["minimum_days_span"]*DAY or len(t)<PICK["minimum_reports_total"]:
            continue
        bins=np.diff(t.searchsorted(when+DAY*np.arange(-4,1)))
        if bins.min()<PICK["minimum_reports_last_each_of_four_days"]:
            continue
        if when-t[-1]>PICK["max_last_report_age_hours"]*HOUR:
            continue
        angle=np.sin(np.deg2rad(lat-lat[-1])/2)**2+np.cos(np.deg2rad(lat))*np.cos(np.deg2rad(lat[-1]))*np.sin(np.deg2rad(lon-lon[-1])/2)**2
        if 12742.0176*np.arcsin(np.sqrt(angle.max()))<PICK["minimum_max_distance_from_last_km"]:
            continue
        order=hashlib.sha256(f"2021-FFT|{date}|{key}".encode()).hexdigest()
        roster.append((order,key,len(t),int(when-t[-1]),int(bins.min())))
    roster=sorted(roster)
    summary=pd.DataFrame(roster,columns=["rank_hash","spotterId","n","lag_s","min_day_count"])
    summary["selected"]=np.arange(len(summary))<PICK["limit"]
    selected=table[table.spotterId.isin(summary.loc[summary.selected,"spotterId"])]
    return summary,selected.reset_index(drop=True)


def inputs(date,fetch=True):
    at=epoch(date)
    folder=HISTORY/date
    frames=[]
    for left in range(at-20*DAY,at,2*DAY):
        right=left+2*DAY
        if not fetch and not (folder/"raw"/f"{left}-{right}.csv.gz").exists():
            raise FileNotFoundError(date,left)
        frames.append(load_block(folder/"raw",left,right))
    raw=merge(frames)
    roster,selected=names_and_history(raw,date)
    for filename,df in [("roster.csv",roster),("training.csv",selected)]:
        target=folder/filename
        data=df.to_csv(index=False,lineterminator="\n").encode()
        if target.exists():
            if target.read_bytes()!=data:
                raise ValueError(f"Precomputed file mismatch {target}")
        elif fetch:
            target.write_bytes(data)
        else:
            raise FileNotFoundError(target)
    counts=raw[raw["epoch [s]"]>=at-4*DAY].groupby(["spotterId",(raw["epoch [s]"]-at)//DAY]).size()
    best_minimum=counts.unstack(fill_value=0).reindex(columns=range(-4,0),fill_value=0).min(axis=1).max()
    return dict(date=date,platforms=int(raw.spotterId.nunique()),eligible=len(roster),selected=int(selected.spotterId.nunique()),
                n=len(selected),latest=utc(selected["epoch [s]"].max()) if len(selected) else None,
                best_four_day_minimum=int(best_minimum) if len(counts) else 0,sha256=sha(folder/"training.csv"))


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={d:pool.submit(inputs,d) for d in DATES}
        for day,job in jobs.items():
            if job.exception():
                print(day,str(job.exception())[:280],flush=True)
            else:
                print(job.result(),flush=True)
        if any(j.exception() for j in jobs.values()):
            raise SystemExit(1)
