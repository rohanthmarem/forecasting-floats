import json
import shutil
import subprocess
import sys
import time

from shared import CLEAN, HOME, PLAN, STORE, sha, stamp
import draw
import run

FROZEN = HOME / "frozen"
CHECK_DATES = ["2024-10-28", "2023-12-23"]


def fresh_environment(name):
    folder = CLEAN / "envs" / name
    if folder.exists():
        shutil.rmtree(folder)
    subprocess.run(["uv", "venv", "--no-config", "--python", PLAN["runtime"]["python"], str(folder)], check=True)
    python = folder / "bin/python"
    subprocess.run(["uv", "pip", "install", "--no-config", "--only-binary", ":all:", "--default-index", "https://pypi.org/simple",
                    "--python", str(python), "-r", str(FROZEN / name / "requirements.txt")], check=True)
    return python


def size_mb(folder):
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()) / 1e6


def freeze(name):
    source, target = CLEAN / name / "submission", FROZEN / name
    if target.exists():
        raise SystemExit(f"{name} is already frozen")
    if size_mb(source) > PLAN["runtime"]["submission_limit_mb"]:
        raise SystemExit(f"{name} is over the size limit: {size_mb(source):.1f} MB")
    links = [str(path) for path in source.rglob("*") if path.is_symlink()]
    if links:
        raise SystemExit(f"{name} holds links to other files: {links}")
    shutil.copytree(source, target)
    print(name, "fingerprint", draw.fingerprint(target), f"{size_mb(target):.2f} MB", flush=True)


def rehearse(name):
    python = fresh_environment(name)
    before = draw.fingerprint(FROZEN / name)
    report = {"fingerprint": before, "runs": []}
    for date in CHECK_DATES:
        hashes = []
        for attempt in (1, 2):
            output = STORE / "freeze_check" / name / date / str(attempt)
            if output.exists():
                shutil.rmtree(output)
            started = time.time()
            code = run.run(FROZEN / name, STORE / "package/dev" / date / "input", output, python, PLAN["runtime"]["minutes_per_date"])
            files = {path.name: sha(path) for path in sorted(output.iterdir())}
            hashes.append(files)
            report["runs"].append({"date": date, "attempt": attempt, "exit": code, "seconds": round(time.time() - started, 1), "files": files})
            print(name, date, "run", attempt, "exit", code, f"{time.time() - started:.0f}s", flush=True)
        if len(hashes[0]) != 2 or hashes[0] != hashes[1]:
            print(name, date, "DID NOT REPEAT OR DID NOT WRITE BOTH FILES", flush=True)
    report["unchanged"] = draw.fingerprint(FROZEN / name) == before
    report["checked"] = stamp(int(time.time()))
    (HOME / "record" / f"freeze_{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(name, "submission unchanged by the runs:", report["unchanged"])


if __name__ == "__main__":
    action, name = sys.argv[1:]
    {"freeze": freeze, "rehearse": rehearse}[action](name)
