import argparse
import csv
import hashlib
import io
import json
from datetime import datetime,timezone
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from late import runs,deadline
from tracks import CUTOFF, HOUR, TRAIN, DAY
from weather import wind_files

PRIMARY="noon"
METHODS=("noon","evening","gps","velocity")
FOLDER=Path("results/locked")
SEED_HASH="59b2dde3a7c2014d01294ff6de786109526bd528f5d737182ce99b8d05c3a240"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc(epoch):
    return datetime.fromtimestamp(int(epoch),timezone.utc).isoformat()


def inputs(method):
    if method not in METHODS:
        raise ValueError(method)
    yield Path(TRAIN)
    if method in ("velocity","gps"):
        return
    early=sorted(set(wind_files(CUTOFF,"gfs")) | set(wind_files(CUTOFF,"gefs")))
    for name in early:
        yield Path("data/wind")/name
    if method=="evening":
        for model,cycle,lead in runs(CUTOFF):
            yield Path(f"data/wind/{model}_{cycle:%Y%m%d%H}_{lead:03d}.npz")
    base = CUTOFF-5*HOUR
    for step in range(-150,247,6):
        cycle=datetime.fromtimestamp(base+min(step,0)*HOUR,timezone.utc)
        yield Path(f"data/waves/wave_{cycle:%Y%m%d%H}_{max(step,0):03d}.npz")
    for d in (range(0,3) if method=="evening" else range(1,4)):
        run=datetime.fromtimestamp(base-d*DAY,timezone.utc)
        yield Path(f"data/sea/ssh_{run:%Y%m%d}_021.npz")


def modules(method):
    names=["predict","tracks"]
    if method=="gps":
        names.append("gps")
    elif method=="velocity":
        names.append("replay")
    else:
        names.extend(["assimilation","current","drift","ensemble","fields","late","weather"])
    return [Path(name+".py") for name in names]


def inventory():
    rows = []
    seen = {}
    for name in METHODS:
        for path in inputs(name):
            seen.setdefault(path,set()).add(name)
    for path,names in sorted(seen.items()):
        row=[str(path),",".join(sorted(names)),digest(path)]
        if path.suffix==".npz":
            with np.load(path) as data:
                limit=CUTOFF if "noon" in names else deadline(CUTOFF)
                if not (data["issued"]<=data["published"]<=limit and data["issued"]<=data["valid"]):
                    raise ValueError(path)
                row.extend([utc(data[k]) for k in ["issued","published","valid"]]+[str(data["url"])])
        else:
            if row[2]!=SEED_HASH:
                raise ValueError("Training bytes differ from the original")
            row.extend([""]*4)
        rows.append(row)
    out = io.StringIO()
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow(["file","methods","sha256","issued_utc","published_utc","valid_utc","source"])
    writer.writerows(rows)
    return out.getvalue()


def isolated(method, destination):
    with TemporaryDirectory() as scratch:
        root=Path(scratch)
        for path in set(inputs(method)) | set(modules(method)):
            target=root/path
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
        subprocess.run([sys.executable,"-B","-E","-s","predict.py",method],cwd=root,check=True)
        shutil.copyfile(root/"submission.csv",destination)


def build(path):
    (path/"inputs.csv").write_text(inventory())
    code=set().union(*(modules(name) for name in METHODS)) | {Path("freeze.py")}
    manifest=dict(primary=PRIMARY,observations_end_exclusive=utc(CUTOFF),evening_limit=utc(deadline(CUTOFF)),
                  files_sha256=digest(path/"inputs.csv"),code={str(p):digest(p) for p in sorted(code)},forecasts={})
    for name in METHODS:
        target=path/(name+".csv")
        isolated(name,target)
        manifest["forecasts"][name]=digest(target)
        print(name,manifest["forecasts"][name],flush=True)
    (path/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")


def confirm_files(path):
    manifest=json.loads((path/"manifest.json").read_text())
    if manifest["primary"]!=PRIMARY or manifest["files_sha256"]!=digest(path/"inputs.csv"):
        raise ValueError("Bad input manifest")
    for name,signature in manifest["forecasts"].items():
        if digest(path/(name+".csv"))!=signature:
            raise ValueError(f"Forecast changed for {name}")
    for name,signature in manifest["code"].items():
        if digest(name)!=signature:
            raise ValueError(f"Changed prediction source {name}")
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opt=parser.parse_args()
    with TemporaryDirectory() as scratch:
        path=Path(scratch)
        build(path)
        if opt.check:
            original=confirm_files(FOLDER)
            if original!=confirm_files(path):
                raise ValueError("Result differs from frozen forecast")
            print("All inputs, prediction code and four forecasts match the frozen hashes.")
        else:
            shutil.copytree(path,FOLDER)
            print("Frozen forecast manifest",digest(FOLDER/"manifest.json"))
