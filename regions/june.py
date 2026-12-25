import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path[:0] = [str(HOME.parent / "clean2021/frozen/opus"), str(HOME.parent / "bench")]
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import run
from choice import best_points
from clouds import FROZEN, PRACTICE, REPLAY, STORE, fingerprint

LEADS = [2, 4, 6, 8, 10]
SETTINGS = json.loads((FROZEN / "parameters.json").read_text())["settings"]
PYTHON = Path.home() / ".t3/scratch/ocean-holdout/judge/.venv/bin/python"


def opus_pins(name):
    with np.load(STORE / f"{name}.npz") as saved:
        parts = [pd.DataFrame(best_points(cloud.astype(float), LEADS, SETTINGS["blur"], SETTINGS["least_blur_km"]), columns=["latitude", "longitude"])
                 .assign(buoy=buoy, day=LEADS) for buoy, cloud in zip(saved["buoys"].tolist(), saved["clouds"])]
    return pd.concat(parts, ignore_index=True)[["buoy", "day", "latitude", "longitude"]]


def astra_pins(date):
    target = HOME / "june" / date
    if not target.exists():
        assert run.run(REPLAY / "frozen/astra", PRACTICE / date / "input", target, PYTHON, 5) == 0
    return target


if __name__ == "__main__":
    assert fingerprint(REPLAY / "frozen/astra") == json.loads((REPLAY / "builds.json").read_text())["astra"]
    recovered = opus_pins("contest").merge(pd.read_csv(REPLAY / "predictions/opus/contest/point.csv"), on=["buoy", "day"])
    gap = np.abs(recovered.latitude_x - recovered.latitude_y).max(), np.abs(recovered.longitude_x - recovered.longitude_y).max()
    print("recovered contest pins", len(recovered), "largest gap in degrees", gap)
    assert max(gap) < 0.01
    dates = sorted(p.name for p in PRACTICE.iterdir())
    with ThreadPoolExecutor(3) as pool:
        print(*pool.map(astra_pins, dates), sep="\n")
    for date in dates:
        opus_pins(date).to_csv(HOME / "june" / date / "opus.csv", index=False)
