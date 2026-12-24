from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
BENCH = ROOT / "bench"
BLIND = ROOT / "blind"
STORE = HOME / "store"
CLEAN = Path.home() / ".t3/scratch/float-bench"
PRIVATE = HOME / "private"
sys.path += [str(BENCH), str(BLIND / "src")]

PLAN = json.loads((BENCH / "plan.json").read_text())
COHORT = PLAN["cohort"]
LEADS = PLAN["leads_days"]
HOUR = 3600
DAY = 24 * HOUR
OLD_SEED = "2021-FFT"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cutoff_of(date):
    return int(datetime.fromisoformat(f"{date}T{COHORT['cutoff_utc']}+00:00").timestamp())


def clock(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc)


def stamp(epoch):
    return clock(epoch).strftime("%Y-%m-%dT%H:%M:%SZ")
