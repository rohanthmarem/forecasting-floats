from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from forcing import weather_jobs,sea_jobs,path_for
from protocol import BASE,CODE,ROOT,DATES,HISTORY,FORCING,LOCK,METHODS,LEADS,REVEAL,RULES,HOUR,DAY,epoch,sha,utc,write_json
from reports import inputs


def model():
    original=BASE/"legacy_manifest.json"
    if sha(original)!=RULES["model_manifest_sha256"]:
        raise ValueError("Modified reference manifest")
    manifest=json.loads(original.read_text())
    for name,digest in manifest["code"].items():
        if sha(CODE/name)!=digest:
            raise ValueError(name)
    return manifest


def inventory(date,legacy=False):
    at=epoch(date)
    folder=ROOT/"data" if legacy else FORCING
    train=(ROOT/"data" if legacy else HISTORY/date)/"training.csv"
    yield train,["data/training.csv",sha(train),"","","",""]
    for kind,args in [*weather_jobs(date),*sea_jobs(date)]:
        relative=path_for((kind,args)).relative_to(FORCING)
        location=folder/relative
        cycle,lead=args[-2:] if kind=="wind" else args[:2]
        with np.load(location) as data:
            issued,published,valid=(int(data[k]) for k in ("issued","published","valid"))
            if not (int(cycle.timestamp())==issued<=published<=at and issued+lead*HOUR==valid):
                raise ValueError((location,utc(issued),utc(published),utc(valid)))
            if kind=="sea" and valid>at:
                raise ValueError("Late ocean forecast")
            yield location,["data/"+str(relative),sha(location),utc(issued),utc(published),utc(valid),str(data["url"])]


def run(date,dest,legacy=False):
    at=epoch(date)
    manifest=model()
    dest.mkdir(exist_ok=False,parents=True)
    if not legacy:
        overview=inputs(date,fetch=False)
        write_json(dest/"cohort.json",overview)
        if not overview["selected"]:
            return overview
    with TemporaryDirectory() as dirpath:
        root=Path(dirpath)
        for name in manifest["code"]:
            shutil.copyfile(CODE/name,root/name)
        shutil.copyfile(BASE/"ocean.py",root/"ocean.py")
        seen=set()
        with (dest/"inputs.csv").open("w",newline="") as fh:
            writer=csv.writer(fh,lineterminator="\n")
            writer.writerow(["file","sha256","issued","published","valid","source"])
            for source,row in inventory(date,legacy):
                target=root/row[0]
                target.parent.mkdir(parents=True,exist_ok=True)
                if legacy and row[0]=="data/training.csv":
                    if sha(source)!="59b2dde3a7c2014d01294ff6de786109526bd528f5d737182ce99b8d05c3a240":
                        raise ValueError("Different 2021 release")
                    training=pd.read_csv(source)
                    training=training[training["epoch [s]"]>=at-20*DAY]
                    training.to_csv(target,index=False)
                    row[1]=sha(target)
                else:
                    shutil.copyfile(source,target)
                if row[0] in seen or sha(target)!=row[1]:
                    raise ValueError(source)
                seen.add(row[0])
                writer.writerow(row)
        subprocess.run([sys.executable,"-I","-B","ocean.py",str(at)],cwd=root,check=True)
        access=json.loads((root/"access.json").read_text())
        for method in METHODS:
            expected=seen if method=="noon" else {"data/training.csv"}
            if set(access[method])!=expected:
                raise ValueError((method,set(access[method])^expected))
            output=root/(method+".csv")
            if legacy:
                if method!="persistence" and sha(output)!=manifest["forecasts"][method]:
                    raise ValueError((method,sha(output)))
                shutil.copyfile(output,dest/output.name)
            else:
                publish(output,dest/output.name,date)
        write_json(dest/"access.json",access)
    if legacy:
        return {m:sha(dest/(m+".csv")) for m in METHODS if m!="persistence"}
    return overview


def publish(raw,destination,date):
    training=pd.read_csv(HISTORY/date/"training.csv",dtype={"spotterId":str})
    keys=set(training.spotterId)
    with raw.open() as source,destination.open("w",newline="") as output:
        rows=csv.reader(source)
        if len(next(rows))!=1+2*len(LEADS):
            raise ValueError("Wrong checkpoint count")
        writer=csv.writer(output,lineterminator="\n")
        writer.writerow(["spotterId","day","time","latitude","longitude"])
        for key,*positions in rows:
            keys.remove(key)
            if len(positions)!=2*len(LEADS):
                raise ValueError(key)
            for day,lat,lon in zip(LEADS,positions[::2],positions[1::2],strict=True):
                if not (-90<=float(lat)<=90 and 0<=float(lon)<360):
                    raise ValueError((key,day,lat,lon))
                writer.writerow([key,day,utc(epoch(date)+day*DAY),lat,lon])
        if keys:
            raise ValueError(keys)


def generate(date):
    with TemporaryDirectory() as directory:
        folder=Path(directory)/date
        summary=run(date,folder)
        target=LOCK/date
        if target.exists():
            if fingerprints(target)!=fingerprints(folder):
                raise ValueError(f"Different predictions {date}")
        else:
            if (BASE/"commit.json").exists() or REVEAL.exists():
                raise PermissionError("Predictions sealed")
            shutil.copytree(folder,target)
        print(date,summary["selected"],summary["n"],flush=True)


def fingerprints(folder):
    return {p.name:sha(p) for p in folder.iterdir() if p.is_file()}


if __name__=="__main__":
    if sys.argv[1:]==["--legacy"]:
        with TemporaryDirectory() as directory:
            hashes=run("2021-11-22",Path(directory)/"test",legacy=True)
            write_json(BASE/"legacy_check.json",hashes)
            print("Exact 2021 forecast matches",hashes,flush=True)
    else:
        subset=sys.argv[1:] or DATES
        if not set(subset)<=set(DATES):
            raise ValueError(subset)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(generate,subset))
