import numpy as np
import pandas as pd

from protocol import RESULTS,RULES,METHODS,HISTORY,REVEAL,DAY,epoch
from summarize import frames
from replay import distances


def describe_tracks(tracks):
    for date,group in tracks.groupby("date",sort=True):
        def series(path):
            source=pd.read_csv(path,dtype={"spotterId":str})
            return {key:part for key,part in source.groupby("spotterId")}
        before=series(HISTORY/date/"training.csv")
        after=series(REVEAL/date/"reports.csv")
        def positions(data):
            return data.longitude.to_numpy()+1j*data.latitude.to_numpy()
        for row in group.itertuples():
            key=row.spotterId
            last=before[key]
            z=positions(last)
            recent=z[last["epoch [s]"].to_numpy()>=epoch(date)-3*DAY]
            checked=after[key] if key in after else last.iloc[0:0]
            until=checked[checked["epoch [s]"]<=epoch(date)+10*DAY]
            future=positions(until)
            yield dict(date=date,spotterId=key,reports_20d=len(z),max_offset_20d=distances(z,z[-1]).max(),
                       unique_3d=len(np.unique(recent)),p90_offset_3d=np.quantile(distances(recent,z[-1]),.9),
                       reports_10d=len(future),max_offset_10d=distances(future,z[-1]).max(initial=np.nan) if not len(future) else distances(future,z[-1]).max(),
                       unique_10d=len(np.unique(future)))


def diagnostics(folder=RESULTS):
    score,detail=frames(folder)
    main=detail[detail["mode"]=="main"]
    points=main.pivot_table(index=["date","spotterId"],columns="method",values="points",aggfunc="sum")
    points=points[METHODS].reset_index()
    points["first"]=~points.duplicated("spotterId")
    offsets=pd.DataFrame(describe_tracks(points))
    stats=points.merge(offsets,on=["date","spotterId"],validate="one_to_one")
    by_lead=main.groupby(["date","day","method"]).agg(n=("km","count"),median_km=("km","median"),
                within_4=("km",lambda s: (s<4).sum()),survived=("survived","sum"),points=("points","sum")).reset_index()
    by_lead["running_points"]=by_lead.groupby(["date","method"]).points.cumsum()
    by_lead["lowest_median"]=by_lead.groupby(["date","day"]).median_km.transform("min")==by_lead.median_km
    for name,table in [("tracks.csv",stats),("per_day.csv",by_lead)]:
        data=table.to_csv(index=False,float_format="%.10g",lineterminator="\n").encode()
        path=folder/name
        if path.exists() and path.read_bytes()!=data:
            raise ValueError(name)
        if not path.exists():
            path.write_bytes(data)
    return stats,by_lead


if __name__=="__main__":
    stats,by_lead=diagnostics()
    print("Lowest median error by lead")
    print(by_lead.groupby(["method","day"]).lowest_median.sum().unstack())
    print("First appearance of each platform")
    print(stats.loc[stats["first"],METHODS].sum())
    print("Primary date")
    print(by_lead.loc[by_lead.date==RULES["primary_date"]].round(2).to_string(index=False))
    high=stats[stats.persistence==190]
    print("Perfect stationary predictions",len(high))
    print(high[["date","spotterId","p90_offset_3d","max_offset_10d",*METHODS]].round(3).to_string(index=False))
