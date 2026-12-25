import json
from pathlib import Path

import numpy as np
import pandas as pd

from bench_distance import distance
from clouds import PRACTICE, REPLAY
from measure import KEY, ROOT, add_pins

HOME = Path(__file__).resolve().parent


def assemble(date, folder, truth, forecasts):
    history = pd.read_csv(folder / "history.csv", dtype={"buoy": str}).sort_values("epoch")
    cutoff = float((folder / "cutoff.txt").read_text().split()[0])
    last = history.groupby("buoy")[["latitude", "longitude"]].last()
    recent = history[history.epoch >= cutoff - 72 * 3600]
    reach = distance(recent.latitude, recent.longitude, *last.loc[recent.buoy].to_numpy().T)
    mobility = pd.Series(reach, index=recent.buoy.to_numpy()).groupby(level=0).quantile(0.9)
    table = truth.rename(columns={"latitude": "truth_lat", "longitude": "truth_lon"}).assign(date=date, mobility_km=truth.buoy.map(mobility))
    table = table[table.mobility_km > 1].reset_index(drop=True)
    keys = pd.MultiIndex.from_frame(table[["buoy", "day"]])
    places = {pin: frame.set_index(["buoy", "day"]).loc[keys, ["latitude", "longitude"]].to_numpy() for pin, frame in forecasts.items()}
    return add_pins(table, places | {"stay_put": last.loc[table.buoy].to_numpy()})


def practice_table():
    parts = []
    for folder in sorted(PRACTICE.iterdir()):
        truth = pd.read_csv(folder / "truth.csv", dtype={"buoy": str})
        forecasts = {"opus": pd.read_csv(HOME / "june" / folder.name / "opus.csv"), "astra": pd.read_csv(HOME / "june" / folder.name / "point.csv")}
        still = truth.merge(pd.concat([forecasts["opus"]]), on=["buoy", "day"], how="left", indicator=True)
        forecasts["opus"] = pd.concat([forecasts["opus"], forecasts["astra"].merge(still[still._merge == "left_only"][["buoy", "day"]])])
        parts.append(assemble(folder.name, folder / "input", truth, forecasts))
    return pd.concat(parts).sort_values(KEY).reset_index(drop=True)


def contest_table():
    ids = json.loads((REPLAY / "ids.json").read_text())
    saved = pd.read_csv(ROOT / "post/data/replay-2021.csv")
    saved = saved[saved.observed].assign(buoy=lambda t: t.spotterId.map(ids))
    forecasts = {pin: saved[saved.method == pin].rename(columns={"forecast_lat": "latitude", "forecast_lon": "longitude"}) for pin in ("opus", "astra")}
    truth = forecasts["opus"][["buoy", "day", "actual_lat", "actual_lon"]].rename(columns={"actual_lat": "latitude", "actual_lon": "longitude"})
    return assemble("contest", REPLAY / "challenge", truth, forecasts).sort_values(KEY).reset_index(drop=True)
