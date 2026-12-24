import sys
from itertools import product

import numpy as np
import pandas as pd

from current import prepare, geostrophy, motion, assemble
from tracks import HOUR, DAY, PRACTICE, TRAIN, history, load_tracks, LEADS
from replay import VALIDATION, grade, distances, observe, points


def targets(tracks, names, at):
    truth = np.full((len(names), 5), np.nan+0j)
    for row, key in enumerate(names):
        for i, lead in enumerate(LEADS):
            z = observe(tracks[key], at+DAY*lead, "linear" if lead == 10 else "strict")
            if z is None:
                break
            truth[row, i] = z
    return truth


def stats(predictions, truth):
    if predictions.shape != truth.shape or not np.isfinite(predictions).all():
        raise ValueError("Missing or invalid forecast")
    error = distances(predictions, truth)
    cutoff = np.isfinite(error)
    d = np.where(cutoff, error, 1e6)
    awards = points(d)
    survive = np.logical_and.accumulate(d <= 32, axis=1)
    return dict(n=int(cutoff.sum()), points=awards.sum(), median=np.nanmedian(error),
                close=np.sum(survive*np.exp(-.5*(d/14)**2)*np.sqrt(LEADS/2)), km2=np.nanmedian(error[:,0]),
                km10=np.nanmedian(error[:,-1]), inside2=survive[:,0].sum(), inside10=survive[:,-1].sum(),
                **{f"d{l}": s for l,s in zip(LEADS, awards.sum(axis=0))})


def trials():
    yield "no_map", 3., dict(geo=0.)
    yield "map_only", 3., dict(geo=.9, decay=.01)
    yield "map", 3., {}
    for geo, width in product([.35,.75,1.], [1.5,3.,5.]):
        yield f"g{geo}_s{width}", width, dict(geo=geo)
    for key, values in (("local", [.25,1.,2.]), ("decay", [1.,2.,10.,100.]), ("span", [.5,.9,2.,3.]),
                        ("lagged",[True]), ("inertial",[.8]), ("spatial",[100])):
        for v in values:
            yield f"{key}_{v}", 3., {key:v}


def datasets(dates):
    for month, path in [("202111", TRAIN), ("202106", PRACTICE)]:
        selected = [date for date in dates if date.startswith(month)]
        if not selected:
            continue
        tracks = load_tracks(path)
        for date in selected:
            at = int(pd.Timestamp(date+"T17:00Z").timestamp())
            if not (min(t.t[0] for t in tracks.values())+5*DAY < at <= max(t.t[-1] for t in tracks.values())-10*DAY+HOUR):
                raise ValueError("Not a complete validation window")
            past = history(tracks, at)
            f = prepare(past, at)
            yield date, f, past, tracks, targets(tracks, f.names, at)


def run(dates, variants):
    rows = []
    for date, f, past, tracks, truth in datasets(dates):
        for i, (model, width, options) in enumerate(variants()):
            z = motion(f, geostrophy(f.at, width), **options)
            result = stats(z, truth)
            if i == 0:
                table = grade(tracks, assemble(past, f, z), f.at, "linear")
                assert result["points"] == table.points.sum() and result["n"] == len(table)
            rows.append(dict(date=date, model=model, **result))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    dates = sys.argv[1:] or VALIDATION
    df = run(dates, trials)
    if not sys.argv[1:]:
        df.to_csv("results/sea_validation.csv", index=False)
    print(df.groupby("model")[["points","close","median","km2","km10","inside10"]].mean().sort_values("close",ascending=False).round(1).to_string())
