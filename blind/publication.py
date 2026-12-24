import csv
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from threading import local
import time
import requests

from protocol import BASE, DATES, LOCK, epoch, utc

CLIENT=local()


def check(record):
    date,entry=record
    if not hasattr(CLIENT,"pool"):
        CLIENT.pool=requests.Session()
    url=entry["source"]
    for attempt in range(4):
        try:
            reply=CLIENT.pool.head(url,timeout=(10,45),allow_redirects=True)
            reply.raise_for_status()
            published=utc(parsedate_to_datetime(reply.headers["Last-Modified"]).timestamp())
            if not (entry["issued"]<=published==entry["published"]<=utc(epoch(date))):
                raise ValueError(url,published,entry["published"])
            return date,entry["file"],entry["issued"],published,utc(epoch(date)),entry["valid"],url
        except requests.RequestException:
            if attempt>=3:
                raise
            time.sleep(2**attempt)


def records():
    for date in DATES:
        directory=LOCK/date
        if not (directory/"cohort.json").exists():
            raise FileNotFoundError(directory)
        if (directory/"inputs.csv").exists():
            with (directory/"inputs.csv").open() as handle:
                for row in csv.DictReader(handle):
                    if row["source"]:
                        yield date,row


if __name__=="__main__":
    items=list(records())
    path=BASE/"publication.csv"
    with ThreadPoolExecutor(max_workers=5) as pool, path.open("w") as handle:
        writer=csv.writer(handle,lineterminator="\n")
        writer.writerow(["start","file","issued","last_modified","cutoff","valid","url"])
        for i,row in enumerate(pool.map(check,items),1):
            writer.writerow(row)
            if i%300==0 or i==len(items):
                print("Verified",i,"of",len(items),flush=True)
