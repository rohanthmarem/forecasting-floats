from collections import Counter

import numpy as np
import pandas as pd

from protocol import METHODS, RESULTS, RULES
from summarize import frames


def resample_dates(differences):
    values=[int(v) for v in differences]
    n=len(values)
    masses={0:1}
    for _ in range(n):
        next_masses=Counter()
        for subtotal,count in masses.items():
            for value in values:
                next_masses[subtotal+value]+=count
        masses=next_masses
    total=n**n
    if sum(masses.values())!=total:
        raise ValueError("Date resampling mass")
    def quantile(k):
        running=0
        for key,count in sorted(masses.items()):
            running+=count
            if running*40>=k*total:
                return key/n
        raise ValueError(k)
    return quantile(1),quantile(39)


def robustness(folder=RESULTS):
    scores,_=frames(folder)
    raw=scores[(scores["mode"]=="main")&(scores.selected>0)].pivot(index="date",columns="method",values="points")
    comparisons=[]
    for name in METHODS[1:]:
        gap=raw[RULES["primary"]]-raw[name]
        lo,hi=resample_dates(gap)
        comparisons.append(dict(control=name,n=len(gap),wins=(gap>0).sum(),losses=(gap<0).sum(),
                                mean_point_difference=gap.mean(),observed_min=gap.min(),observed_max=gap.max(),
                                date_bootstrap_p025=lo,date_bootstrap_p975=hi))
    drifters=pd.read_csv(folder/"tracks.csv",dtype={"spotterId":str})
    cuts=[]
    for label,g in (("all",drifters),("primary",drifters[drifters.date==RULES["primary_date"]]),
                    ("first_appearance",drifters[drifters["first"]])):
        for subset,t in (("all",g),("p90_last_3d_above_400m",g[g.p90_offset_3d>.4]),
                         ("p90_last_3d_at_most_400m",g[g.p90_offset_3d<=.4])):
            cuts.append(dict(group=label,exploratory_subset=subset,n=len(t),**t[METHODS].sum().to_dict()))
    outputs={"posthoc_dates.csv":pd.DataFrame(comparisons),"posthoc_motion.csv":pd.DataFrame(cuts)}
    for name,table in outputs.items():
        data=table.to_csv(index=False,float_format="%.10g",lineterminator="\n").encode()
        path=folder/name
        if path.exists() and path.read_bytes()!=data:
            raise ValueError(name)
        if not path.exists():
            path.write_bytes(data)
    return outputs


if __name__=="__main__":
    for table in robustness().values():
        print(table.round(2).to_string(index=False))
