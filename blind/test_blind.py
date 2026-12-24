import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import BASE, DATES, METHODS, LEADS, PLAN, RULES, HISTORY, LOCK, HOUR, DAY, epoch, sha, utc
import audit_score
import commitment
import forecast
import judge
import reports
import reveal
from tracks import Track
from replay import points,observe


def test_original_models():
    original=forecast.model()
    matched=json.loads((BASE/"legacy_check.json").read_text())
    assert len(original["code"])==12
    assert set(matched)=={"noon","gps","velocity"}
    assert all(original["forecasts"][key]==digest for key,digest in matched.items())


def test_disjoint():
    assert sha(PLAN)=="942a3e03439460d1d872d04ae6bf652dc0958ca4411041b61964c27ace2f7cca"
    assert len(DATES)==10 and RULES["primary_date"]=="2023-11-22"
    for date in DATES:
        intervals=list(reveal.ranges(date))
        assert intervals[0][0]==epoch(date)
        assert all(a[1]==b[0] for a,b in zip(intervals,intervals[1:]))
        assert intervals[-1][1]==epoch(date)+10*DAY+6*HOUR+1
        for other in set(DATES)-{date}:
            assert epoch(other)<=epoch(date) or intervals[-1][1]<=epoch(other)-20*DAY


def test_published_times_match_archives():
    with (BASE/"publication.csv").open() as stream:
        records=list(csv.DictReader(stream))
    assert len(records)==len({item["url"] for item in records})==1935
    lookup={(item["start"],item["file"]):item for item in records}
    for date in DATES:
        if not commitment.cohort(date)["selected"]:
            continue
        with (LOCK/date/"inputs.csv").open() as handle:
            for row in csv.DictReader(handle):
                if row["source"]:
                    audited=lookup.pop((date,row["file"]))
                    assert audited["last_modified"]==row["published"]<=utc(epoch(date))
                    assert audited["url"]==row["source"]
    assert not lookup


def test_no_uncommitted_fetch(tmp_path,monkeypatch):
    monkeypatch.setattr(commitment,"COMMIT",tmp_path/"none.json")
    monkeypatch.setattr(reveal,"REVEAL",tmp_path/"prohibited")
    monkeypatch.setattr(reveal,"load_block",lambda *a:pytest.fail("premature access"))
    with pytest.raises(ValueError,match="SHA-256"):
        reveal.reveal("0"*64)
    assert not (tmp_path/"prohibited").exists()


def test_observation_boundary():
    at=epoch(DATES[0])
    raw=f'platform_code,time,latitude,longitude\n,UTC,N,E\n123,{utc(at)},39,-44\n'.encode()
    with pytest.raises(ValueError):
        reports.decode(raw,at-DAY,at)
    table=reports.merge([reports.decode(raw,at,at+1)])
    with pytest.raises(ValueError):
        reports.names_and_history(table,DATES[0])


def test_scores():
    cases=[([3,3,7,7,3],145),([7,25,25,15,3],113),([15,25,33,3,3],1),([0,0,0,0,0],190),([32,0,0,0,0],185)]
    for errors,expected in cases:
        assert points(np.array(errors)).sum()==expected
    for d in LEADS:
        for error in [0,3.99,4.,7.99,8.,15.99,16.,31.99,32.,32.01]:
            idx=LEADS.index(d)
            errs=np.zeros(5)
            errs[idx]=error
            assert points(errs)[idx]==audit_score.award(d,error)


def test_strict_gap_edges():
    assert audit_score.fix([0,10,20],{0:(1,3),10:(7,9),20:(3,5)},10,False)==(7,9)
    assert audit_score.fix([0,10,20],{0:(1,3),10:(7,9),20:(3,5)},10,True)==(2,4)
    for t in [6*HOUR,6*HOUR+1]:
        stamps=np.array([0,t])
        pos=np.array([1+2j,4+8j])
        answer=observe(Track(stamps,pos),2*HOUR)
        other=audit_score.fix(list(stamps),{0:(2,1),t:(8,4)},2*HOUR,True)
        if t>6*HOUR:
            assert answer is None and other is None
        else:
            assert answer==2+4j and other==(4,2)


def test_scoring_synthetic(tmp_path,monkeypatch):
    date=DATES[0]
    at=epoch(date)
    here=tmp_path/date
    here.mkdir()
    raw=tmp_path/"positions.csv.gz"
    monkeypatch.setattr(audit_score,"blocks",lambda _: [raw])
    monkeypatch.setattr(audit_score,"LOCK",tmp_path)
    monkeypatch.setattr(judge,"HISTORY",tmp_path)
    monkeypatch.setattr(judge,"LOCK",tmp_path)
    monkeypatch.setattr(judge,"cohort",lambda _: {"selected":4})
    before=[]
    keys=["123","223","323","423"]
    for key in keys:
        for i in range(1,481):
            t=at-i*HOUR
            before.append((key,utc(t),t,40,-53))
    pd.DataFrame(before,columns=["spotterId","timestamp","epoch [s]","latitude","longitude"]).to_csv(here/"training.csv",index=False)
    with gzip.open(raw,"wt",newline="") as blob,(here/"noon.csv").open("w",newline="") as out:
        rows=csv.writer(blob)
        rows.writerow(reports.COLUMNS)
        rows.writerow(["","UTC","N","E"])
        pred=csv.writer(out)
        pred.writerow(["spotterId","day","time","latitude","longitude"])
        for key in keys:
            for day in LEADS:
                t=at+day*DAY
                pred.writerow([key,day,utc(t),40,307])
                if key=="423" or (key=="323" and day==6):
                    continue
                offset=int(key=="223" and day==4)
                for h in (-1,0,1):
                    for noise in (-.001,.001):
                        rows.writerow([key,utc(t+h*HOUR),40+offset+noise+int(key=="123" and h==0),-53])
    samples=audit_score.recorded(date,set(keys))
    frame=reports.merge([reports.decode(gzip.decompress(raw.read_bytes()),at,at+11*DAY)])
    for mode,expected in [("main",20),("strict",210)]:
        tracks=judge.to_tracks(date,frame,mode=="strict")
        full,row=judge.measure(date,"noon",mode,tracks,samples)
        assert row["points"]==row["audit_points"]==expected
        assert row["complete"]==2
        assert row["verified"]==12
        assert row["available"]==14
        assert full.loc[full.spotterId=="323","points"].sum()==15
        assert full.loc[full.spotterId=="223","points"].sum()==5
        assert full.loc[full.spotterId=="423","points"].sum()==0
        assert full.loc[full.spotterId=="323","source"].to_list()[-2:]==["after gap","after gap"]


@pytest.mark.parametrize("date",DATES)
def test_roster_and_inputs(date):
    summary=commitment.cohort(date)
    assert summary==reports.inputs(date,fetch=False)
    assert summary["selected"]==min(summary["eligible"],90)
    paths=set(commitment.forecast_paths(date))
    if not summary["selected"]:
        assert date=="2024-02-23" and summary["best_four_day_minimum"]==7
        assert not (LOCK/date/"noon.csv").exists()
        return
    assert (LOCK/date/"noon.csv") in paths
    assert summary["selected"]==(24 if date=="2024-06-26" else 90)
    frame=pd.read_csv(HISTORY/date/"roster.csv",dtype={"spotterId":str})
    assert frame.rank_hash.to_list()==sorted(hashlib.sha256(f"2021-FFT|{date}|{key}".encode()).hexdigest() for key in frame.spotterId)
    assert (frame.selected==(np.arange(len(frame))<90)).all()
    assert frame.min_day_count.min()>=12
    assert frame.lag_s.min()>0 and frame.lag_s.max()<=6*HOUR
    access=json.loads((LOCK/date/"access.json").read_text())
    rows=list(csv.DictReader((LOCK/date/"inputs.csv").read_text().splitlines()))
    assert len(rows)==216
    assert set(access["noon"])=={r["file"] for r in rows}
    assert all(access[k]==["data/training.csv"] for k in METHODS[1:])
    for row in rows[1:]:
        assert row["issued"]<=row["published"]<=utc(epoch(date))
        if row["file"].startswith("data/sea/"):
            assert row["valid"]<utc(epoch(date))
