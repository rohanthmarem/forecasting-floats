from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from current import prepare
from drift import drift
from ensemble import BASE, set_forecast, summaries, field_for
from experiments import DATES, average_score, report
from late import late_winds
from validate import datasets, stats


def evaluate(date):
    _,f,past,_,truth = next(datasets([date]))
    later = prepare(past,f.at,late_winds(f.at))
    rows = []
    for prefix,fleet,delayed in [("noon",f,False),("evening",later,True)]:
        paths = set_forecast(fleet,delayed)
        paths.update(dict(summaries(paths)))
        paths["swap_map"]=drift(fleet,BASE,field_for(fleet,BASE,not delayed))
        for name,z in paths.items():
            rows.append(dict(date=date,model=f"{prefix}_{name}",smooth=average_score(z,truth),**stats(z,truth)))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=pd.DataFrame([r for batch in pool.map(evaluate,DATES) for r in batch])
    data.to_csv("results/ensemble_validation.csv", index=False)
    print(report(data).to_string())
