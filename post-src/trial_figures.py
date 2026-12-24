import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

import evaluate
import replay
from bench.score import darpa_points, skill
from tracks import CUTOFF, TRAIN, load_tracks

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "post/assets/results"
TEST = ROOT / "clean2021"
METHODS = ["opus", "astra", "persistence", "velocity"]


def trial_figures():
    DATA.mkdir(exist_ok=True)
    brief = TEST / "brief.txt"
    hashes = json.loads((TEST / "protocol.json").read_text())["files"]
    assert hashlib.sha256(brief.read_bytes()).hexdigest() == hashes["clean2021/brief.txt"]
    shutil.copyfile(brief, DATA / "june-brief.txt")
    runner = ROOT / "bench/run.py"
    assert hashlib.sha256(runner.read_bytes()).hexdigest() == hashes["bench/run.py"]
    shutil.copyfile(runner, DATA / "sandbox.py.txt")
    history = load_tracks(TRAIN)
    truth = evaluate.observations()[1]
    references = pd.read_csv(ROOT / "headtohead/record/result/checkpoints.csv")
    still = references.query("entry == 'persistence' and moving")
    records, awards, later = {}, [], []
    for method in METHODS:
        if method in ("astra", "opus"):
            folder = TEST / "results"
            a = pd.read_csv(folder / f"{method}_checkpoints.csv")
            t = pd.read_csv(folder / f"{method}_secondary.csv")
        else:
            a = replay.grade(truth, replay.baselines(history, CUTOFF, 3 if method == "velocity" else 0))
            t = references[references.entry == method]
        complete = a[a.spotterId.isin(a[a.day == 10].spotterId)]
        moving = t[t.moving]
        assert len(a) == 427 and len(complete) == 375
        assert t.date.nunique() == 24 and len(t) == 10660 and moving.scored.sum() == 10379
        records[method] = dict(total=int(a.points.sum()), complete=int(complete.points.sum()),
                               points=darpa_points(t), moving=darpa_points(moving),
                               skill=round(skill(moving, still), 2),
                               median=moving[moving.scored].groupby("day").km.median().round(1).tolist())
        awards.append(a[["spotterId", "day", "km", "points"]].assign(method=method))
        later.append(moving[moving.scored].groupby(["date", "day"]).km.agg(["count", "mean", "median"]).reset_index().assign(method=method))
    pd.concat(awards).to_csv(DATA / "replay.csv", index=False)
    pd.concat(later).to_csv(DATA / "daily-errors.csv", index=False, float_format="%.8f")
    print(records)
    return records
