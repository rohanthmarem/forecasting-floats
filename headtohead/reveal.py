import json
import subprocess
import sys
import time

import pandas as pd

import buoys
from package import rename
from score import locate_truth
from shared import BENCH, HOME, LEADS, PRIVATE, STORE, cutoff_of, sha, stamp

RECORD = HOME / "record"
TEST = STORE / "test"


def score(truth, out):
    command = [sys.executable, "-B", str(BENCH / "score.py"), str(TEST / "cohort.csv"), str(truth), str(TEST / "entries"), str(out)]
    print(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def rehearse():
    cohort = pd.read_csv(TEST / "cohort.csv", dtype={"buoy": str})
    dummy = cohort.merge(pd.DataFrame({"day": LEADS}), how="cross").rename(columns={"start_lat": "truth_lat", "start_lon": "truth_lon"})
    dummy["truth_lat"] += .1
    dummy[["date", "buoy", "day", "truth_lat", "truth_lon"]].to_csv(TEST / "dummy_truth.csv", index=False)
    score(TEST / "dummy_truth.csv", TEST / "dummy_scores")


def seal():
    path = RECORD / "forecasts.sha256"
    if path.exists():
        raise SystemExit("Already sealed")
    lines = [f"{sha(file)}  {file.relative_to(TEST).as_posix()}" for file in [TEST / "cohort.csv", *sorted((TEST / "entries").rglob("*.csv"))]]
    path.write_text("\n".join(lines) + "\n")
    print(len(lines), "files sealed at", stamp(int(time.time())), "SHA-256", sha(path))


def still_sealed(expected):
    path = RECORD / "forecasts.sha256"
    if sha(path) != expected:
        raise SystemExit("The seal does not match the posted hash")
    names = set()
    for line in path.read_text().splitlines():
        digest, name = line.split("  ")
        names.add(name)
        if sha(TEST / name) != digest:
            raise SystemExit(f"{name} changed after sealing")
    if names != {"cohort.csv", *(p.relative_to(TEST).as_posix() for p in (TEST / "entries").rglob("*.csv"))}:
        raise SystemExit("Forecast files were added or removed after sealing")


def reveal(expected):
    still_sealed(expected)
    dates = json.loads((RECORD / "draw.json").read_text())["dates"]
    truths = []
    for date in dates:
        names = pd.read_csv(PRIVATE / "names" / f"{date}.csv", dtype=str)
        later = buoys.later_reports(date)
        later = rename(later[later.platform_code.isin(names.platform_code)], dict(zip(names.platform_code, names.buoy)))
        truths.append(locate_truth(later, cutoff_of(date)).assign(date=date))
        print(date, f"{len(truths[-1])} of {len(names) * len(LEADS)} positions found", flush=True)
    pd.concat(truths)[["date", "buoy", "day", "truth_lat", "truth_lon"]].to_csv(TEST / "truth.csv", index=False, lineterminator="\n")
    score(TEST / "truth.csv", RECORD / "result")
    print("truth SHA-256", sha(TEST / "truth.csv"))


if __name__ == "__main__":
    {"rehearse": rehearse, "seal": seal, "reveal": lambda: reveal(sys.argv[2])}[sys.argv[1]]()
