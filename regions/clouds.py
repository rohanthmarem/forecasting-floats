import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "clean2021"
FROZEN = REPLAY / "frozen/opus"
STORE = ROOT / "regions/clouds"
MONTHS = ROOT / "headtohead/store/test"
PRACTICE = REPLAY / "kit/dev"


def cases():
    yield "contest", REPLAY / "challenge"
    for folder in sorted(PRACTICE.iterdir()):
        yield folder.name, folder / "input"
    for date in json.loads((REPLAY / "protocol.json").read_text())["dates"]:
        yield date, MONTHS / date / "input"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(folder):
    total = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        total.update(f"{path.relative_to(folder).as_posix()}|{digest(path)}\n".encode())
    return total.hexdigest()


def record(case):
    name, source = case
    target = STORE / f"{name}.npz"
    if target.exists():
        return name, "kept", 0
    sys.path.insert(0, str(FROZEN))
    import numpy as np
    import predict

    kept, simulate = {}, predict.clouds

    def recorded(cutoff, tracks, leads, forcing, parameters):
        result = simulate(cutoff, tracks, leads, forcing, parameters)
        kept["clouds"] = result
        kept["ends"] = [tuple(track[-1]) for track in tracks]
        return result

    start = time.monotonic()
    predict.clouds = recorded
    with TemporaryDirectory() as folder:
        sys.argv = ["predict.py", str(source), folder]
        predict.main()
        made = digest(Path(folder) / "point.csv")
    predict.clouds = simulate
    locked = REPLAY / "predictions/opus" / name / "point.csv"
    if locked.exists() and made != digest(locked):
        return name, "MISMATCH", time.monotonic() - start
    _, history, _, _ = predict.read_case(source)
    owners = {tuple(track[-1]): buoy for buoy, track in history.items() if len(track)}
    pairs = [(owners[end], cloud) for end, cloud in zip(kept["ends"], kept["clouds"]) if cloud is not None]
    np.savez_compressed(target, buoys=np.array([b for b, _ in pairs]), clouds=np.stack([c for _, c in pairs]).astype(np.float32))
    return name, "matched" if locked.exists() else "practice", time.monotonic() - start


if __name__ == "__main__":
    os.nice(15)
    STORE.mkdir(exist_ok=True)
    assert fingerprint(FROZEN) == json.loads((REPLAY / "builds.json").read_text())["opus"]
    with ProcessPoolExecutor(int(sys.argv[1]), max_tasks_per_child=1) as pool:
        for name, state, seconds in pool.map(record, cases()):
            print(name, state, round(seconds), flush=True)
