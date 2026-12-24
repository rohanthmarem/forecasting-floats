from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time

from commitment import verify, cohort
from protocol import DATES, DAY, HOUR, REVEAL, HISTORY, epoch, utc, write_json, sha
from reports import load_block, merge


def ranges(date):
    start=epoch(date)
    for d in range(0,10,2):
        left=start+d*DAY
        right=left+2*DAY+(6*HOUR+1 if d==8 else 0)
        yield left,right


def blocks(date):
    return [REVEAL/date/"raw"/f"{a}-{b}.csv.gz" for a,b in ranges(date)]


def observations(date,fetch=False):
    if not cohort(date)["selected"]:
        raise ValueError("Empty cohort")
    folder=REVEAL/date
    if not fetch and not all(path.exists() for path in blocks(date)):
        raise FileNotFoundError("Missing scoring data")
    rows=merge([load_block(folder/"raw",a,b) for a,b in ranges(date)])
    keys=set()
    import csv
    with (HISTORY/date/"roster.csv").open() as f:
        for row in csv.DictReader(f):
            if row["selected"]=="True":
                keys.add(row["spotterId"])
    subset=rows.loc[rows.spotterId.isin(keys)].reset_index(drop=True)
    target=folder/"reports.csv"
    data=subset.to_csv(index=False,lineterminator="\n").encode()
    if not target.exists() and fetch:
        target.write_bytes(data)
    if data!=target.read_bytes():
        raise ValueError("Changed verification data")
    return subset


def retrieve(date):
    df=observations(date,fetch=True)
    print(date,len(df),df.spotterId.nunique(),"with reports",flush=True)


def reveal(expected):
    plan=verify(expected)
    start=REVEAL/"opened.json"
    if not start.exists():
        write_json(start,dict(sha256=expected,first_request_at_or_after=utc(time.time())))
    info=json.loads(start.read_text())
    if not (info["sha256"]==expected and info["first_request_at_or_after"]>plan["committed_utc"]):
        raise ValueError("Reveal order")
    dates=[d for d in DATES if plan["counts"][d]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(retrieve,dates))
    records={}
    for date in dates:
        for path in blocks(date):
            for part in (path,path.with_suffix(".json")):
                records[str(part.relative_to(REVEAL))]=sha(part)
            stamp=json.loads(path.with_suffix(".json").read_text())["retrieved"]
            if stamp<info["first_request_at_or_after"]:
                raise ValueError("Response before commitment")
        records[date+"/reports.csv"]=sha(REVEAL/date/"reports.csv")
    write_json(REVEAL/"manifest.json",records)


def verify_reveal(expected):
    original=verify(expected)
    start=json.loads((REVEAL/"opened.json").read_text())
    if start["sha256"]!=expected or start["first_request_at_or_after"]<=original["committed_utc"]:
        raise ValueError("Bad reveal")
    metadata=json.loads((REVEAL/"manifest.json").read_text())
    for date in DATES:
        if not original["counts"][date]:
            continue
        for raw in blocks(date):
            for file in (raw,raw.with_suffix(".json"),REVEAL/date/"reports.csv"):
                if sha(file)!=metadata[str(file.relative_to(REVEAL))]:
                    raise ValueError(file)
            if json.loads(raw.with_suffix(".json").read_text())["retrieved"]<start["first_request_at_or_after"]:
                raise ValueError(raw)
    return original


if __name__=="__main__":
    reveal(sys.argv[1])
