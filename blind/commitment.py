from datetime import datetime,timezone
from pathlib import Path
import csv
import json
import sys

from protocol import BASE, PLAN, HISTORY, CODE, DATES, LOCK, METHODS, LEADS, REVEAL, FORCING, sha, epoch, utc, RULES, DAY, write_json

COMMIT=BASE/"commit.json"
FILES=("legacy_manifest.json","legacy_check.json","protocol.py","forcing.py","reports.py","ocean.py","forecast.py","commitment.py","reveal.py","judge.py","audit_score.py","test_blind.py","publication.py","requirements.txt")


def cohort(date):
    return json.loads((LOCK/date/"cohort.json").read_text())


def forecast_paths(date):
    group=LOCK/date
    pre=HISTORY/date
    count=cohort(date)["selected"]
    yield group/"cohort.json"
    yield pre/"training.csv"
    yield pre/"roster.csv"
    for t in range(epoch(date)-20*DAY,epoch(date),2*DAY):
        name=pre/"raw"/f"{t}-{t+2*DAY}.csv.gz"
        yield name
        yield name.with_suffix(".json")
    if count==0:
        return
    yield group/"access.json"
    yield group/"inputs.csv"
    with (group/"inputs.csv").open() as file:
        inventory=list(csv.DictReader(file))
    for record in inventory:
        local=Path(record["file"]).relative_to("data")
        item=pre/local if local.name=="training.csv" else FORCING/local
        if sha(item)!=record["sha256"]:
            raise ValueError(item)
        if record["source"]:
            if not record["issued"]<=record["published"]<=utc(epoch(date)):
                raise ValueError(item)
            yield item
    with (pre/"roster.csv").open() as fh:
        roster={row["spotterId"] for row in csv.DictReader(fh) if row["selected"]=="True"}
    if len(roster)!=count:
        raise ValueError(date)
    for name in METHODS:
        file=group/(name+".csv")
        with file.open() as fh:
            predictions=list(csv.DictReader(fh))
        required={(key,d,utc(epoch(date)+DAY*d)) for key in roster for d in LEADS}
        got={(row["spotterId"],int(row["day"]),row["time"]) for row in predictions}
        if len(predictions)!=len(required) or got!=required:
            raise ValueError(file)
        yield file


def paths():
    yield PLAN
    yield BASE/"publication.csv"
    for fname in FILES:
        yield BASE/fname
    yield from sorted(CODE.glob("*.py"))
    for date in DATES:
        yield from forecast_paths(date)


def digests():
    return {str(p.relative_to(BASE)):sha(p) for p in paths()}


def verify(expected):
    if not COMMIT.exists() or sha(COMMIT)!=expected:
        raise ValueError("Supply the original public SHA-256")
    meta=json.loads(COMMIT.read_text())
    current=digests()
    if current!=meta["sha256"]:
        diff={k for k in current.keys()|meta["sha256"].keys() if current.get(k)!=meta["sha256"].get(k)}
        raise ValueError(f"Changed after commitment: {sorted(diff)[:10]}")
    return meta


def seal():
    from forecast import model
    if REVEAL.exists() or COMMIT.exists():
        raise PermissionError("Already sealed or unblinded")
    manifest=model()
    for name,value in json.loads((BASE/"legacy_check.json").read_text()).items():
        if value!=manifest["forecasts"][name]:
            raise ValueError(name)
    hashes=digests()
    counts={date:cohort(date)["selected"] for date in DATES}
    meta=dict(primary=RULES["primary"],primary_date=RULES["primary_date"],methods=METHODS,counts=counts,
              positions_per_method=sum(counts.values())*len(LEADS),sha256=hashes,
              committed_utc=utc(datetime.now(timezone.utc).timestamp()))
    write_json(COMMIT,meta)
    digest=sha(COMMIT)
    print("Verified",len(verify(digest)["sha256"]),"files")
    print(meta["counts"],meta["positions_per_method"],"positions per method")
    print(meta["committed_utc"],digest)


if __name__=="__main__":
    if sys.argv[1:]==["--seal"]:
        seal()
    else:
        print("Verified",len(verify(sys.argv[1])["sha256"]),"files")
