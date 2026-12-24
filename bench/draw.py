from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
from pathlib import Path

PLAN = json.loads((Path(__file__).resolve().parent / "plan.json").read_text())


def fingerprint(folder):
    folder = Path(folder)
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(f"{path.relative_to(folder).as_posix()}|{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def seed_from(submission_hashes):
    if len(submission_hashes) < 2 or len(set(submission_hashes)) != len(submission_hashes):
        raise ValueError("Every build must be frozen before the draw")
    plan_hash = hashlib.sha256((Path(__file__).resolve().parent / "plan.json").read_bytes()).hexdigest()
    return hashlib.sha256("|".join([plan_hash, *sorted(submission_hashes)]).encode()).hexdigest()


def months():
    year, month = map(int, PLAN["test"]["first_month"].split("-"))
    last = tuple(map(int, PLAN["test"]["last_month"].split("-")))
    while (year, month) <= last:
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def candidates(seed, year, month):
    days = [date(year, month, d) for d in range(1, PLAN["test"]["last_day_of_month"] + 1)]
    return sorted(days, key=lambda day: hashlib.sha256(f"{seed}|{day}".encode()).hexdigest())


def answers_survive(day):
    start = datetime.combine(day, time.fromisoformat(PLAN["cohort"]["cutoff_utc"]), timezone.utc)
    end = start + timedelta(days=max(PLAN["leads_days"]), hours=PLAN["max_gap_hours"])
    outages = [tuple(map(datetime.fromisoformat, pair)) for pair in PLAN["test"]["archive_outages_utc"]]
    return all(end <= first or start >= last for first, last in outages)


def draw(seed, feasible):
    chosen, unavailable = [], []
    gap = timedelta(days=PLAN["test"]["minimum_spacing_days"])
    for year, month in months():
        for day in candidates(seed, year, month):
            if (not chosen or day - chosen[-1] >= gap) and answers_survive(day) and feasible(day):
                chosen.append(day)
                break
        else:
            unavailable.append(f"{year}-{month:02d}")
    return chosen, unavailable
