from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from protocol import BASE, DATES, LOCK, RESULTS, sha
from forecast import run, fingerprints
from reveal import verify_reveal
from judge import judge
from summarize import summarize
from diagnostics import diagnostics
from robustness import robustness

DIGEST="8627e664b35c0e2be49741ffe86ea530b540c76c7322e39257e12d422a3fc0f2"


def offline(event,args):
    if event in {"socket.connect","socket.getaddrinfo","socket.sendto"}:
        raise PermissionError("Network disabled during offline replay")


def check_predictions(date):
    with TemporaryDirectory() as directory:
        predictions=Path(directory)/date
        overview=run(date,predictions)
        if fingerprints(predictions)!=fingerprints(LOCK/date):
            raise ValueError("Different forecasts for "+date)
        return overview["selected"]


def reproduce():
    sys.addaudithook(offline)
    meta=verify_reveal(DIGEST)
    print(f'All {len(meta["sha256"])} committed files and withheld response hashes verified.',flush=True)
    with TemporaryDirectory() as folder:
        original=run("2021-11-22",Path(folder)/"legacy",legacy=True)
        print("Original 2021 forecast hashes matched for",", ".join(original),flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        counts=list(workers.map(check_predictions,DATES))
    if counts!=[meta["counts"][date] for date in DATES]:
        raise ValueError("Different fleet sizes")
    print(f'{len(meta["methods"])} methods x {meta["positions_per_method"]} positions match exactly.',flush=True)
    with TemporaryDirectory() as scratch:
        target=Path(scratch)
        judge(DIGEST,target)
        summarize(target)
        diagnostics(target)
        robustness(target)
        files=fingerprints(target)
        for name,digest in files.items():
            if sha(RESULTS/name)!=digest:
                raise ValueError(name)
        print("All",len(files),"results tables reproduced byte for byte with the network disabled.",flush=True)


if __name__=="__main__":
    reproduce()
