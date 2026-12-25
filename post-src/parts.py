import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "post/data"
for old in folder.glob("*.bin"):
    old.unlink()
parts = {}
for name in ["float-data.zip", "histories.zip", "monthly-checkpoints.csv.gz", "forcing-index.csv"]:
    raw = (folder / name).read_bytes()
    files = []
    for n in range(0, len(raw), 1000000):
        part = raw[n:n + 1000000]
        key = hashlib.sha256(part).hexdigest()[:20] + ".bin"
        (folder / key).write_bytes(part)
        files.append(key)
    parts[name.removesuffix(".gz")] = files
(root / "post-src/parts.json").write_text(json.dumps(parts))
print("wrote", sum(len(v) for v in parts.values()), "bin parts")
