import sys

import numpy as np

from tracks import CUTOFF, TRAIN, LEADS, load_tracks, submit


def forecast(method):
    tracks=load_tracks(TRAIN)
    if len(tracks)!=90 or any(tr.t[-1]>=CUTOFF for tr in tracks.values()):
        raise ValueError("Expected the original 20-day training release")
    if method=="velocity":
        from replay import baselines
        return baselines(tracks,CUTOFF,3)
    if method=="gps":
        from gps import gps,GPS
        names,positions=gps(tracks,CUTOFF,GPS(neighbors=10))
        out={key:np.full(len(LEADS),tr.z[-1]) for key,tr in tracks.items()}
        out.update(dict(zip(names,positions)))
        return out
    from current import prepare, assemble
    from ensemble import set_forecast, center
    from late import late_winds
    if method not in ("noon","evening"):
        raise ValueError(method)
    after = method=="evening"
    air = late_winds(CUTOFF) if after else None
    fleet=prepare(tracks,CUTOFF,air)
    paths=set_forecast(fleet,after)
    return assemble(tracks,fleet,center(list(paths.values())))


if __name__=="__main__":
    submit(forecast(sys.argv[1]),"submission.csv")
