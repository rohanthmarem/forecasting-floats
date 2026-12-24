from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import sys
import time

import pandas as pd

from shared import CLEAN, HOME, PLAN, STORE, sha
import draw
import references
import run
from freeze import FROZEN

RECORD = HOME / "record"
TEST = STORE / "test"


def files_in(folder):
    return {path.name: sha(path) for path in sorted(folder.iterdir())} if folder.exists() else {}


def forecast(name, date, attempt):
    log = RECORD / "runs" / f"{name}_{date}_{attempt}.json"
    if log.exists():
        return json.loads(log.read_text())
    output = (TEST / "entries" if attempt == 1 else TEST / "repeats") / name / date
    if output.exists():
        shutil.rmtree(output)
    started = time.time()
    code = run.run(FROZEN / name, TEST / date / "input", output, CLEAN / "envs" / name / "bin/python", PLAN["runtime"]["minutes_per_date"])
    if code != 0:
        for path in output.iterdir():
            path.unlink()
    result = {"name": name, "date": date, "attempt": attempt, "exit": code, "seconds": round(time.time() - started, 1), "files": files_in(output)}
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(result) + "\n")
    return result


if __name__ == "__main__":
    dates = json.loads((RECORD / "draw.json").read_text())["dates"]
    committed = json.loads((RECORD / "commit.json").read_text())["builds"]
    names = [name for name in sys.argv[1:] if name != "references"]
    for name in names:
        if draw.fingerprint(FROZEN / name) != committed[name]:
            raise SystemExit(f"{name} is not the committed build")
    if "references" in sys.argv[1:]:
        for date in dates:
            history = pd.read_csv(TEST / date / "input/history.csv", dtype={"buoy": str})
            references.forecast(date, history, TEST / "entries")
        print("references done for", len(dates), "dates", flush=True)
    lanes = [(name, attempt) for attempt in (1, 2) for name in names]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda lane: [forecast(lane[0], date, lane[1]) for date in dates], lanes))
    for name in names:
        for date in dates:
            first, second = (forecast(name, date, attempt) for attempt in (1, 2))
            print(name, date, "exit", first["exit"], second["exit"], f"{first['seconds']}s {second['seconds']}s",
                  "identical" if first["files"] == second["files"] and first["files"] else "DIFFERENT OR MISSING", flush=True)
