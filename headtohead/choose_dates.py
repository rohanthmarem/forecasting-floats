import json
import time

from shared import BENCH, HOME, PLAN, sha, stamp
import buoys
import draw
import forcing
from freeze import FROZEN

RECORD = HOME / "record"
BUILDS = ["astra-1", "opus-1"]


def feasible(day):
    date = str(day)
    path = RECORD / "feasible" / f"{date}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        answer = {"forcing": forcing.all_in_time(date), "eligible": None}
        if answer["forcing"]:
            answer["eligible"] = len(buoys.eligible(buoys.history_reports(date), date))
        path.write_text(json.dumps(answer) + "\n")
        print(date, answer, flush=True)
    answer = json.loads(path.read_text())
    return answer["forcing"] and answer["eligible"] >= PLAN["test"]["minimum_eligible_buoys"]


def commit():
    record = {"bench": {path.name: sha(path) for path in sorted(BENCH.iterdir()) if path.is_file()},
              "builds": {name: draw.fingerprint(FROZEN / name) for name in BUILDS}, "at": stamp(int(time.time()))}
    path = RECORD / "commit.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved["bench"], saved["builds"]) != (record["bench"], record["builds"]):
            raise SystemExit("Something changed after the commitment")
        return saved
    path.write_text(json.dumps(record, indent=1) + "\n")
    return record


if __name__ == "__main__":
    record = commit()
    seed = draw.seed_from(list(record["builds"].values()))
    chosen, missing = draw.draw(seed, feasible)
    (RECORD / "draw.json").write_text(json.dumps({"seed": seed, "dates": [str(day) for day in chosen], "missing_months": missing}, indent=1) + "\n")
    print("seed", seed)
    print(len(chosen), "dates:", *chosen)
    print("missing months:", missing)
