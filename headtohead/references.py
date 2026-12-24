import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

import forcing
from shared import BLIND, LEADS, PLAN, cutoff_of, sha, stamp

MANIFEST = json.loads((BLIND / "legacy_manifest.json").read_text())


def forecast(date, history, destination):
    at = cutoff_of(date)
    with TemporaryDirectory() as name:
        folder = Path(name).resolve()
        for file, expected in MANIFEST["code"].items():
            if sha(BLIND / "src" / file) != expected:
                raise ValueError(f"{file} is not the frozen version")
            shutil.copyfile(BLIND / "src" / file, folder / file)
        shutil.copyfile(BLIND / "ocean.py", folder / "ocean.py")
        for job in forcing.jobs(date):
            target = folder / "data" / forcing.file_name(job)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(forcing.saved(job, date), target)
        table = history.rename(columns={"buoy": "spotterId", "epoch": "epoch [s]"})
        table["timestamp"] = [stamp(epoch) for epoch in table["epoch [s]"]]
        table[["spotterId", "timestamp", "epoch [s]", "latitude", "longitude"]].to_csv(folder / "data/training.csv", index=False)
        subprocess.run([sys.executable, "-I", "-B", "ocean.py", str(at)], cwd=folder, check=True)
        for method in PLAN["references"]:
            target = destination / method / date
            target.mkdir(parents=True, exist_ok=True)
            with (folder / f"{method}.csv").open() as source, (target / "point.csv").open("w", newline="") as output:
                rows, writer = csv.reader(source), csv.writer(output, lineterminator="\n")
                next(rows)
                writer.writerow(["buoy", "day", "latitude", "longitude"])
                for buoy, *places in rows:
                    writer.writerows([buoy, day, lat, lon] for day, lat, lon in zip(LEADS, places[::2], places[1::2], strict=True))


if __name__ == "__main__":
    from shared import STORE
    destination = STORE / "dev_references"
    for date in sys.argv[1:]:
        history = pd.read_csv(STORE / "package/dev" / date / "input/history.csv", dtype={"buoy": str})
        forecast(date, history, destination)
        print(date, "done", flush=True)
