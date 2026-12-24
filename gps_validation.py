from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from experiments import average_score, DATES, report
from gps import GPS, gps
from tracks import load_tracks, history, TRAIN, PRACTICE
from validate import stats, targets


def candidates():
    cfg = GPS()
    yield "base",cfg
    for key,values in dict(width=[30.,100.,200.],days=[3.,10.],background=[0.,.4],wind=[.3,1.5,3.],
                           decay=[.5,2.],travel=[0.,800.],neighbors=[0,10],regional=[0.,.35],
                           blend=[.45,.7]).items():
        for value in values:
            yield f"{key}_{value}",replace(cfg,**{key:value})


def study(date):
    tracks=load_tracks(TRAIN if date.startswith("202111") else PRACTICE)
    when=int(pd.Timestamp(date+"T17:00Z").timestamp())
    inputs=history(tracks,when)
    out=[]
    for label,cfg in candidates():
        keys, pred = gps(inputs,when,cfg)
        truth=targets(tracks,keys,when)
        out.append(dict(date=date,model=label,smooth=average_score(pred,truth),**stats(pred,truth)))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=pd.DataFrame([row for block in pool.map(study,DATES) for row in block])
    data.to_csv("results/gps_validation.csv",index=False)
    print(report(data).to_string())
