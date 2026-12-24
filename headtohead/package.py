import csv
import json
import secrets
import shutil

import numpy as np
import pandas as pd

import buoys
import forcing
from shared import BLIND, CLEAN, DAY, LEADS, OLD_SEED, PLAN, PRIVATE, STORE, cutoff_of
from kit import write_kit
from score import describe_start, locate_truth

DEV = [*PLAN["dev"]["revealed_dates"], *PLAN["dev"]["extra_dates"]]
FACTS = """FORCING FILES

Every file is a NumPy .npz archive. Open it with numpy.load. Times are Unix timestamps in UTC.
All files in an input folder were published at or before that folder's cutoff.

Common to every file
  issued      start time of the model run
  valid       time the field is valid for
  published   time the file appeared on the public server

wind/gfs_<YYYYMMDDHH>_<LLL>.npz and wind/gefs_<YYYYMMDDHH>_<LLL>.npz
  The name gives the run start (UTC) and the lead time in hours.
  wind        float32, shape (2, 93, 185): eastward then northward wind 10 m above the surface, m/s
  grid        latitude 14 + 0.5 i for i = 0..92, longitude -86 + 0.5 j for j = 0..184, degrees north and east
  gfs         NOAA GFS. The 12 UTC run on the cutoff date, leads 0 to 246 every 6 hours,
              and leads 0 and 3 from each of the 30 six-hourly runs before it
  gefs        NOAA GEFS ensemble mean. The 06 UTC run on the cutoff date, leads 0 to 252 every 6 hours

waves/wave_<YYYYMMDDHH>_<LLL>.npz
  fields      float32, shape (3, 93, 185): significant wave height in m, primary wave period in s,
              primary wave direction in degrees clockwise from north that the waves come from
  grid        same as wind. Land and missing cells are 0
  source      NOAA GFS wave model. The 12 UTC run on the cutoff date, leads 0 to 246 every 6 hours,
              and lead 0 from each of the 25 six-hourly runs before it

sea/ssh_<YYYYMMDD>_021.npz
  surf_el     int16, shape (501, 1062): sea surface height in mm. -30000 marks land or missing
  lat, lon    float64 coordinates of the rows and columns, degrees north and east
  source      HYCOM 12 UTC runs from one, two and three days before the cutoff date, lead 21 hours.
              GOFS 3.1 for cutoffs up to July 2024, ESPC-D-V02 for later cutoffs
"""


def original_reports(date):
    if date in PLAN["dev"]["revealed_dates"]:
        names = {"spotterId": "platform_code", "epoch [s]": "epoch"}
        paths = BLIND / "inputs" / date / "training.csv", BLIND / "observed" / date / "reports.csv"
        return [pd.read_csv(path, dtype={"spotterId": str}).rename(columns=names) for path in paths]
    history = buoys.history_reports(date)
    codes = buoys.pick(buoys.eligible(history, date), OLD_SEED, date)
    return [table[table.platform_code.isin(codes)] for table in (history, buoys.later_reports(date))]


def new_names(codes, date):
    path = PRIVATE / "names" / f"{date}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        names = set()
        while len(names) < len(codes):
            names.add("b" + secrets.token_hex(4)[:7])
        pd.DataFrame({"platform_code": sorted(codes), "buoy": sorted(names, key=lambda _: secrets.randbits(64))}).to_csv(path, index=False)
    table = pd.read_csv(path, dtype=str)
    if sorted(table.platform_code) != sorted(codes):
        raise ValueError(f"Saved names for {date} belong to other buoys")
    return dict(zip(table.platform_code, table.buoy, strict=True))


def rename(table, names):
    table = table.assign(buoy=table.platform_code.map(names))
    if table.buoy.isna().any():
        raise ValueError("A buoy has no new name")
    return table[["buoy", "epoch", "latitude", "longitude"]].sort_values(["buoy", "epoch"]).reset_index(drop=True)


def write_input(folder, date, history):
    at = cutoff_of(date)
    if not history.epoch.between(at - 20 * DAY, at - 1).all():
        raise ValueError("History must stop before the cutoff")
    folder.mkdir(parents=True)
    (folder / "cutoff.txt").write_text(f"{at}\n")
    history.to_csv(folder / "history.csv", index=False, lineterminator="\n")
    with (folder / "targets.csv").open("w", newline="") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["buoy", "day", "epoch"])
        rows.writerows([buoy, day, at + day * DAY] for buoy in history.buoy.unique() for day in LEADS)
    forcing.check(date)
    for job in forcing.jobs(date):
        target = folder / "forcing" / forcing.file_name(job)
        target.parent.mkdir(parents=True, exist_ok=True)
        with np.load(forcing.saved(job, date)) as data:
            np.savez_compressed(target, **{key: data[key] for key in data.files if key != "url"})


def build(folder):
    write_kit(folder)
    (folder / "forcing.txt").write_text(FACTS)
    cohorts, truths = [], []
    for date in DEV:
        past, later = original_reports(date)
        names = new_names(past.platform_code.unique(), date)
        history = rename(past, names)
        write_input(folder / "dev" / date / "input", date, history)
        cohorts.append(describe_start(history, cutoff_of(date)).assign(date=date))
        truths.append(locate_truth(rename(later, names), cutoff_of(date)).assign(date=date))
        print(date, len(names), "buoys", len(history), "past reports", len(truths[-1]), "answers", flush=True)
    pd.concat(cohorts)[["date", "buoy", "start_lat", "start_lon", "mobility_km"]].to_csv(folder / "dev/cohort.csv", index=False, lineterminator="\n")
    pd.concat(truths)[["date", "buoy", "day", "truth_lat", "truth_lon"]].to_csv(folder / "dev/truth.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    package = STORE / "package"
    if package.exists():
        shutil.rmtree(package)
    build(package)
