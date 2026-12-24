import csv
import math
import sys
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache

ORIGIN = int(datetime(2021,11,22,17,tzinfo=timezone.utc).timestamp())
LABELS = ("Nov24","Nov26","Nov28","Nov30","Dec2")
ENDPOINTS = "research/endpoints/sofar_archive_dec2_1700_2300Z.csv"


def great_circle(fix, prediction, radius):
    lat1,lon1 = map(math.radians,fix)
    lat2,lon2 = map(math.radians,prediction)
    diff = lon2-lon1
    east = math.cos(lat2)*math.sin(diff)
    north = math.cos(lat1)*math.sin(lat2)-math.sin(lat1)*math.cos(lat2)*math.cos(diff)
    dot = math.sin(lat1)*math.sin(lat2)+math.cos(lat1)*math.cos(lat2)*math.cos(diff)
    return radius*math.atan2(math.hypot(east,north),dot)


def interpolate(reports,times,target):
    after = bisect_left(times,target)
    if after < len(times) and times[after]==target:
        return reports[target]
    if after==0 or after==len(times):
        return None
    before,after = times[after-1:after+1]
    if after-before>21600:
        return None
    return tuple((a*(after-target)+b*(target-before))/(after-before)
                 for a,b in zip(reports[before],reports[after]))


@lru_cache
def reference(include_extra):
    recordings = defaultdict(dict)
    with open("data/competition.csv",newline="") as handle:
        for row in csv.DictReader(handle):
            recordings[row["spotterId"]][int(row["epoch [s]"])] = float(row["latitude"]),float(row["longitude"])
    if include_extra:
        with open(ENDPOINTS,newline="") as handle:
            for row in csv.DictReader(handle):
                if row["time"]=="2021-12-02T17:00:00Z":
                    recordings[row["spotterId"]][ORIGIN+864000]=float(row["lat"]),float(row["lon"])
    actual = {}
    for key,reports in recordings.items():
        times = sorted(reports)
        bins = [bisect_left(times,ORIGIN-86400*k) for k in range(5)]
        if any(a-b<12 for a,b in zip(bins,bins[1:])):
            continue
        for n,label in enumerate(LABELS,1):
            point = interpolate(reports,times,ORIGIN+n*172800)
            if point is None:
                break
            actual[key,n*2]=point
    return set(recordings),actual


def score(path, include_extra=True, radius=6371.0088):
    keys,actual = reference(include_extra)
    seen = set()
    details = {}
    with open(path,newline="") as handle:
        for row in csv.DictReader(handle):
            key=row["spotterId"]
            if key in seen:
                raise ValueError("Duplicate submission")
            seen.add(key)
            active=True
            for n,(label,weight) in enumerate(zip(LABELS,(1,2,5,10,20)),1):
                target=key,n*2
                if target not in actual:
                    break
                place=float(row[label+"lat"]),float(row[label+"lon"])
                error=great_circle(actual[target],place,radius)
                if error>32:
                    active=False
                if not active:
                    amount=0
                elif error<4:
                    amount=5*weight
                elif error<8:
                    amount=2*weight
                elif error<16:
                    amount=weight
                else:
                    amount=(0,0,1,2,5)[n-1]
                details[target]=error,amount,active
    if seen!=keys:
        raise ValueError("Wrong float list")
    return details


if __name__ == "__main__":
    for file in sys.argv[1:]:
        for extra in (False,True):
            rows=score(file,extra)
            days=[sum(v[1] for (k,d),v in rows.items() if d==i) for i in [2,4,6,8,10]]
            print(file,"combined" if extra else "DARPA",len(rows),days,sum(days))
