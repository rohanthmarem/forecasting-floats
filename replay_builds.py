from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import sys

import pandas as pd

import evaluate
import freeze
from bench import draw, run
from tracks import CUTOFF, DAY, LEADS, TRAIN, submit

ROOT = Path(__file__).resolve().parent
MATCH = ROOT / "headtohead"
sys.path.append(str(MATCH))

import forcing
import package
from shared import CLEAN

DATE = "2021-11-22"
FROZEN = MATCH / "frozen"
COMMIT = json.loads((MATCH / "record/commit.json").read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_programs():
    for file, digest in COMMIT["bench"].items():
        require(freeze.digest(ROOT / "bench" / file) == digest, file)
    for name, digest in COMMIT["builds"].items():
        require(draw.fingerprint(FROZEN / name) == digest, name)


def prepare(folder):
    freeze.confirm_files(freeze.FOLDER)
    inventory = pd.read_csv(freeze.FOLDER / "inputs.csv").set_index("file")
    forcing.CACHE = ROOT / "data"
    paths = [f"data/{forcing.file_name(job)}" for job in forcing.jobs(DATE)]
    require(len(paths) == len(set(paths)) == 215, "Unexpected weather, wave or ocean file count")
    used = inventory.loc[[TRAIN, *paths]]
    for path, row in used.iterrows():
        require("noon" in row.methods and freeze.digest(path) == row.sha256, path)
    history = pd.read_csv(TRAIN).rename(columns={"epoch [s]": "epoch", "spotterId": "buoy"})
    require(len(history) == 42154 and history.epoch.max() < CUTOFF, "Wrong training release")
    past = history.loc[history.epoch >= CUTOFF - 20 * DAY, ["buoy", "epoch", "latitude", "longitude"]]
    past = past.sort_values(["buoy", "epoch"])
    require(past.buoy.nunique() == 90 and len(past) == 42064, "Unexpected history")
    package.write_input(folder, DATE, past)
    require(int((folder / "cutoff.txt").read_text()) == CUTOFF, "Wrong forecast origin")
    return {
        "cutoff": freeze.utc(CUTOFF),
        "last_report": freeze.utc(past.epoch.max()),
        "rows": len(past),
        "forcing_files": len(paths),
        "latest_publication": used.published_utc.max(),
        "input_fingerprint": draw.fingerprint(folder),
        "builds": COMMIT["builds"],
    }


def contest_file(points, targets, dest):
    keys = ["buoy", "day"]
    frame = pd.read_csv(points).set_index(keys).sort_index()
    expected = pd.read_csv(targets).set_index(keys).sort_index()
    require(frame.index.is_unique and expected.index.is_unique, "Duplicate forecast or target")
    require(len(frame) == 450 and frame.index.equals(expected.index), "Missing forecast")
    require(frame.latitude.abs().le(90).all() and frame.longitude.abs().le(360).all(), "Bad coordinates")
    positions = frame.longitude + 1j * frame.latitude
    submit({name: group.droplevel("buoy").loc[LEADS].to_numpy()
            for name, group in positions.groupby(level="buoy")}, dest)
    numeric = pd.read_csv(dest, dtype=str)
    numeric["spotterId"] = numeric.spotterId.str.removeprefix("SPOT-").astype(int)
    require(numeric.spotterId.is_unique, "Ambiguous numeric ID")
    numeric.to_csv(dest.with_name(dest.stem + "_numeric.csv"), index=False)


def forecast(name, source, output, scratch):
    python = CLEAN / "envs" / name / "bin/python"
    attempts = []
    for attempt in [1, 2]:
        folder = scratch / f"{name}-{attempt}"
        status = run.run(FROZEN / name, source, folder, python, 30)
        require(status == 0, f"{name} returned {status}")
        hashes = {file: freeze.digest(folder / file) for file in ("point.csv", "ensemble.csv")}
        attempts.append(hashes)
        print(name, attempt, hashes, flush=True)
    require(attempts[0] == attempts[1], f"{name} did not repeat")
    dest = output / f"{name}.csv"
    contest_file(scratch / f"{name}-1/point.csv", source / "targets.csv", dest)
    return name, {**attempts[0], "contest": freeze.digest(dest), "identical_runs": 2}


def predict(output):
    verify_programs()
    with TemporaryDirectory() as name:
        scratch = Path(name)
        source = scratch / "input"
        metadata = prepare(source)
        print(metadata, flush=True)
        output.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(forecast, model, source, output, scratch) for model in COMMIT["builds"]]
            metadata["outputs"] = dict(job.result() for job in results)
        verify_programs()
        require(draw.fingerprint(source) == metadata["input_fingerprint"], "Inputs changed")
        (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


def score(output):
    metadata = json.loads((output / "manifest.json").read_text())
    require(metadata["builds"] == COMMIT["builds"], "Different builds")
    for record in json.loads(Path("sources/origins.json").read_text())["local_copies"]:
        require(freeze.digest(record["file"]) == record["sha256"], record["file"])
    released, augmented = evaluate.observations()
    evaluate.FOLDER = evaluate.OUTPUT = output
    summaries, stress, daily = [], [], []
    for model in COMMIT["builds"]:
        require(freeze.digest(output / f"{model}.csv") == metadata["outputs"][model]["contest"], model)
        summary, checks, days = evaluate.score_model(model, released, augmented)
        summaries.append(summary)
        stress.extend(checks)
        daily.extend(days)
    for records, name in [(summaries, "scores"), (daily, "checkpoints"), (stress, "radius")]:
        frame = pd.DataFrame(records)
        frame.to_csv(output / f"{name}.csv", index=False)
        print(frame.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "score"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"predict": predict, "score": score}[args.action](args.output)
