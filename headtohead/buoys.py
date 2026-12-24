from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import time

import numpy as np
import pandas as pd
import requests

from shared import COHORT, DAY, HOUR, PLAN, STORE, cutoff_of, stamp

COLUMNS = ["platform_code", "time", "latitude", "longitude"]
BLOCK = 2 * DAY
SERVER = ThreadPoolExecutor(max_workers=3)


def address(left, right):
    west, east, south, north = COHORT["query_box_lonlat"]
    kind = COHORT["platform_type"].replace(" ", "%20")
    return (f"{COHORT['source']}?{','.join(COLUMNS)}&platform_type=%22{kind}%22"
            f"&time%3E={stamp(left)}&time%3C{stamp(right)}"
            f"&latitude%3E={south}&latitude%3C={north}&longitude%3E={west}&longitude%3C={east}")


def is_empty_answer(response):
    return response.status_code == 404 and "no matching results" in response.text


def download(left, right):
    for attempt in range(6):
        try:
            response = requests.get(address(left, right), timeout=(15, 180))
            if is_empty_answer(response):
                return (",".join(COLUMNS) + "\n,UTC,degrees_north,degrees_east\n").encode(), response.headers.get("Date")
            response.raise_for_status()
            return response.content, response.headers.get("Date")
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(3 * 2**attempt)


def parse(raw, left, right):
    table = pd.read_csv(io.BytesIO(raw), skiprows=[1], dtype={"platform_code": str})
    if list(table.columns) != COLUMNS:
        raise ValueError("Unexpected columns from the buoy server")
    table["epoch"] = pd.to_datetime(table.time, utc=True).dt.as_unit("s").astype("int64")
    if len(table) and not table.epoch.between(left, right - 1).all():
        raise ValueError("The buoy server answered outside the requested period")
    return table


def block(folder, left, right):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{left}-{right}.csv.gz"
    if not path.exists():
        raw, answered = download(left, right)
        rows = len(parse(raw, left, right))
        record = {"from": stamp(left), "before": stamp(right), "url": address(left, right), "rows": rows,
                  "raw_sha256": hashlib.sha256(raw).hexdigest(), "server_date": answered, "retrieved": stamp(int(time.time()))}
        path.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
        partial = path.with_suffix(".tmp")
        partial.write_bytes(gzip.compress(raw, mtime=0))
        partial.replace(path)
    return parse(gzip.decompress(path.read_bytes()), left, right)


def merge(tables):
    table = pd.concat(tables, ignore_index=True).dropna(subset=COLUMNS)
    return table.groupby(["platform_code", "epoch"], as_index=False)[["latitude", "longitude"]].median()


def reports(kind, date, left, right):
    folder = STORE / kind / date
    edges = [*range(left, right, BLOCK), right]
    if len(edges) > 2 and edges[-1] - edges[-2] < BLOCK / 2:
        edges.pop(-2)
    return merge(list(SERVER.map(lambda pair: block(folder, *pair), zip(edges, edges[1:]))))


def history_reports(date):
    at = cutoff_of(date)
    return reports("history", date, at - COHORT["history_days"] * DAY, at)


def later_reports(date):
    at = cutoff_of(date)
    return reports("answers", date, at, at + max(PLAN["leads_days"]) * DAY + PLAN["max_gap_hours"] * HOUR + 1)


def passes_rules(track, at):
    west, east, south, north = COHORT["latest_box_lonlat"]
    times, lat, lon = (track[c].to_numpy() for c in ("epoch", "latitude", "longitude"))
    if not (west <= lon[-1] <= east and south <= lat[-1] <= north):
        return False
    if times[-1] - times[0] < COHORT["minimum_days_span"] * DAY or len(times) < COHORT["minimum_reports_total"]:
        return False
    if np.diff(times.searchsorted(at + DAY * np.arange(-4, 1))).min() < COHORT["minimum_reports_last_each_of_four_days"]:
        return False
    if at - times[-1] > COHORT["max_last_report_age_hours"] * HOUR:
        return False
    from score import distance
    return distance(lat, lon, lat[-1], lon[-1]).max() >= COHORT["minimum_max_distance_from_last_km"]


def eligible(table, date):
    at = cutoff_of(date)
    if not table.epoch.between(at - COHORT["history_days"] * DAY, at - 1).all():
        raise ValueError("Eligibility may only use reports from before the cutoff")
    return [code for code, track in table.groupby("platform_code") if passes_rules(track, at)]


def pick(codes, seed, date):
    order = sorted(codes, key=lambda code: hashlib.sha256(f"{seed}|{date}|{code}".encode()).hexdigest())
    return order[:COHORT["limit"]]
