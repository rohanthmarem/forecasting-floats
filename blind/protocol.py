from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
PLAN = BASE / "plan.json"
HISTORY = BASE / "inputs"
FORCING = BASE / "forcing"
LOCK = BASE / "locked"
REVEAL = BASE / "observed"
RESULTS = BASE / "results"
CODE = BASE / "src"
DAY = 86400
HOUR = 3600


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def moment(date):
    return datetime.fromisoformat(date + "T17:00:00+00:00")


def epoch(date):
    return int(moment(date).timestamp())


def timestamps():
    return [epoch(date) for date in DATES]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != data:
        raise FileExistsError(path)
    path.write_text(data)


if sha(PLAN) != "942a3e03439460d1d872d04ae6bf652dc0958ca4411041b61964c27ace2f7cca":
    raise ValueError("Changed protocol")
RULES = json.loads(PLAN.read_text())
DATES = RULES["dates"]
METHODS = [RULES["primary"], *RULES["controls"]]
LEADS = RULES["grading"]["leads_days"]
if any(b-a < 31*DAY for a,b in zip(timestamps(),timestamps()[1:])):
    raise ValueError("Overlapping observation windows")
