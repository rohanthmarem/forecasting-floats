import sys
from dataclasses import replace
import pandas as pd

from validate import datasets, stats, VALIDATION
from assimilation import solve, Settings


def options():
    base = Settings()
    yield "joint", base
    for key, values in dict(geo=[0.,.35,.85,1.], smoothing=[1.5,4.5], scale=[30.,45.,90.,150.], age=[2.,3.5,8.,15.],
                            memory=[0.,.25], rotation=[0.,1.5], noise=[.08,.5], slip=[0.,.5],
                            local=[.5], adaptive=[True], lagged=[True], divergent=[.6,1.], advect=[2.,5.],
                            step=[3,6], inertial_rate=[.9,1.1]).items():
        for value in values:
            yield f"{key}_{value}", replace(base, **{key: value})


def variants(dates):
    rows = []
    for date, f, _, _, truth in datasets(dates):
        for name, cfg in options():
            rows.append({"model":name,"date":date,**stats(solve(f,cfg),truth)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = variants(sys.argv[1:] or VALIDATION)
    if not sys.argv[1:]:
        df.to_csv("results/assimilation.csv", index=False)
    print(df.groupby("model")[["points","close","median","km2","km10","inside10"]].mean().sort_values("close",ascending=False).round(1).to_string())
