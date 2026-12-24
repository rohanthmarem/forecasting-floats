import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
SHARED = ["study", "leads_days", "scale_km", "lead_weights", "loss_cap", "earth_radius_km", "max_gap_hours", "mobility", "ensemble_members", "decision"]


def write_kit(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plan = json.loads((HERE / "plan.json").read_text())
    shown = {**{key: plan[key] for key in SHARED}, "models": {}, "references": []}
    (folder / "plan.json").write_text(json.dumps(shown, indent=2) + "\n")
    for name in ("score.py", "run.py", "brief.txt"):
        shutil.copyfile(HERE / name, folder / name)


if __name__ == "__main__":
    write_kit(sys.argv[1])
