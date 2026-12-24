import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

SYSTEM = ["/bin", "/dev", "/usr", "/System", "/Library", "/private/etc", "/private/var/db", "/opt/homebrew"]


def profile(folder, python):
    readable = [folder, python.parent.parent, python.resolve().parent.parent, *SYSTEM]
    allowed = " ".join(f"(subpath {json.dumps(str(path))})" for path in readable)
    return ("(version 1)(allow default)(deny network*)(deny file-read-data)"
            f'(allow file-read-data (literal "/") {allowed})'
            f"(deny file-write*)(allow file-write* (subpath {json.dumps(str(folder))}) (subpath \"/dev\"))")


def run(submission, source, output, python, minutes):
    output, python = Path(output), Path(os.path.abspath(python))
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as name:
        folder = Path(name).resolve()
        shutil.copytree(submission, folder / "submission")
        shutil.copytree(source, folder / "input")
        (folder / "output").mkdir()
        (folder / "tmp").mkdir()
        command = ["/usr/bin/sandbox-exec", "-p", profile(folder, python), str(python), "-I", "-B", "predict.py", str(folder / "input"), str(folder / "output")]
        clean = {"PATH": os.defpath, "HOME": str(folder / "tmp"), "TMPDIR": str(folder / "tmp"), "LANG": "en_US.UTF-8"}
        try:
            code = subprocess.run(command, cwd=folder / "submission", env=clean, timeout=60 * minutes).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        if code == 0:
            for file in ("point.csv", "ensemble.csv"):
                if (folder / "output" / file).is_file():
                    shutil.copyfile(folder / "output" / file, output / file)
    return code


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("python run.py <submission> <input folder> <new output folder> <python of the submission's environment>")
    status = run(*sys.argv[1:5], 30)
    print("exit", status)
    raise SystemExit(0 if status == 0 else 1)
