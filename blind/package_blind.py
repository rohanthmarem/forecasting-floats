import json
from pathlib import Path
import sys
import zipfile

from protocol import BASE,ROOT,REVEAL,RESULTS,sha
from forecast import inventory
from commitment import COMMIT
from reveal import verify_reveal
from reproduce_blind import DIGEST

ARCHIVE=ROOT/"Blind-Floats.zip"


def files():
    plan=verify_reveal(DIGEST)
    yield COMMIT
    for path in plan["sha256"]:
        yield BASE/path
    yield REVEAL/"opened.json"
    yield REVEAL/"manifest.json"
    for f in json.loads((REVEAL/"manifest.json").read_text()):
        yield REVEAL/f
    for name in ["reproduce_blind.py","summarize.py","diagnostics.py","robustness.py","test_blind_results.py","package_blind.py"]:
        yield BASE/name
    yield from RESULTS.glob("*.csv")
    for inp,_ in inventory("2021-11-22",legacy=True):
        yield inp
    yield ROOT/"sources"/"rules.pdf"
    yield ROOT/"sources"/"winners.html"
    for name in ["chart.html","draw.py","chart.template","test_chart.py"]:
        if (BASE/name).exists():
            yield BASE/name


def package():
    listing=sorted(set(files()))
    temp=ARCHIVE.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w") as bundle:
        for p in listing:
            spec=zipfile.ZipInfo(str(p.relative_to(ROOT)),(2026,12,20,15,2,0))
            spec.compress_type=zipfile.ZIP_STORED if p.suffix in {".gz",".npz",".pdf"} else zipfile.ZIP_DEFLATED
            spec.external_attr=0o100644<<16
            bundle.writestr(spec,p.read_bytes())
    with zipfile.ZipFile(temp) as bundle:
        bad=bundle.testzip()
        if bad or len(bundle.namelist())!=len(listing):
            raise ValueError(bad)
    temp.replace(ARCHIVE)
    print(ARCHIVE.name,len(listing),ARCHIVE.stat().st_size,sha(ARCHIVE))


if __name__=="__main__":
    package()
