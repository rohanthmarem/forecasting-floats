from bisect import bisect_left,bisect_right
from collections import defaultdict
import csv
from datetime import datetime,timezone
import gzip
import math
from statistics import median

from protocol import LOCK
from reveal import blocks


def recorded(date,keys):
    pairs=defaultdict(list)
    for path in blocks(date):
        with gzip.open(path,"rt",newline="") as stream:
            reader=csv.DictReader(stream)
            next(reader)
            for row in reader:
                key=row["platform_code"]
                if key not in keys:
                    continue
                t=int(datetime.fromisoformat(row["time"]).timestamp())
                try:
                    lat=float(row["latitude"])
                    lon=float(row["longitude"])
                except ValueError:
                    continue
                if math.isfinite(lat) and math.isfinite(lon):
                    pairs[key,t].append((lat,lon))
    positions={k:{} for k in keys}
    for (key,t),values in pairs.items():
        positions[key][t]=tuple(median(column) for column in zip(*values))
    return positions


def fix(stamps,points,t,strict):
    if not strict and t in points:
        return points[t]
    left,right=bisect_left(stamps,t)-1,bisect_right(stamps,t)
    if left<0 or right>=len(stamps):
        return
    a,b=stamps[left],stamps[right]
    if b-a>21600:
        return
    return tuple((x*(b-t)+y*(t-a))/(b-a) for x,y in zip(points[a],points[b]))


def arc(position,prediction):
    phi,lam=map(math.radians,position)
    theta,lon=map(math.radians,prediction)
    x=math.cos(theta)*math.sin(lon-lam)
    y=math.cos(phi)*math.sin(theta)-math.sin(phi)*math.cos(theta)*math.cos(lon-lam)
    z=math.sin(phi)*math.sin(theta)+math.cos(phi)*math.cos(theta)*math.cos(lon-lam)
    return 6371.0088*math.atan2(math.hypot(x,y),z)


def award(day,km):
    if km<4:
        return {2:5,4:10,6:25,8:50,10:100}[day]
    if km<8:
        return {2:2,4:4,6:10,8:20,10:40}[day]
    if km<16:
        return {2:1,4:2,6:5,8:10,10:20}[day]
    if km<32:
        return {2:0,4:0,6:1,8:2,10:5}[day]
    return 0


def independent(date,method,strict,positions):
    forecast={}
    with (LOCK/date/f"{method}.csv").open() as stream:
        for row in csv.DictReader(stream):
            forecast[row["spotterId"],int(row["day"])]=float(row["latitude"]),float(row["longitude"])
    start=int(datetime.strptime(date,"%Y-%m-%d").replace(hour=17,tzinfo=timezone.utc).timestamp())
    answer={}
    for key,xy in positions.items():
        alive=True
        stamps=sorted(xy)
        for day in (2,4,6,8,10):
            point=fix(stamps,xy,start+day*86400,strict)
            if point is None:
                break
            km=arc(point,forecast[key,day])
            if km>32:
                alive=False
            answer[key,day]=(km,award(day,km) if alive else 0)
    return answer


def cross_check(table,expected):
    got={(r.spotterId,int(r.day)):(float(r.km),int(r.points)) for r in table.itertuples()}
    if got.keys()!=expected.keys():
        raise ValueError(f"Different coverage: {len(got.keys()^expected.keys())}")
    for key,(distance,score) in expected.items():
        km,points=got[key]
        if not math.isclose(km,distance,rel_tol=1e-10,abs_tol=1e-7) or score!=points:
            raise ValueError((key,distance,km,score,points))
    return sum(s for _,s in expected.values())
