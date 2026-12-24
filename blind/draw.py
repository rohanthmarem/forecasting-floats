import json
from protocol import BASE, DATES, LEADS, METHODS, RULES, RESULTS
from summarize import frames


def graph_data():
    score,detail=frames(RESULTS)
    tracks=detail[detail["mode"]=="main"]
    values=tracks.groupby(["date","method","day"]).agg(km=("km","median"),n=("km","count"),points=("points","sum"))
    values["total"]=values.groupby(level=[0,1]).points.cumsum()
    dates=[]
    for date in DATES:
        selected=int(score.loc[score.date==date,"selected"].iloc[0])
        series={}
        if selected:
            for name in METHODS:
                series[name]=[[int(item.total),round(item.km,1),int(item.n)] for item in values.loc[(date,name)].itertuples()]
        dates.append({"id":date,"count":selected,"scores":series})
    return dict(primary=RULES["primary_date"],reference=RULES["reference_points"],days=LEADS,dates=dates)


def render():
    payload=json.dumps(graph_data(),separators=(",",":"),allow_nan=False)
    return (BASE/"chart.template").read_text().replace("DATA_PLACEHOLDER",payload)


if __name__=="__main__":
    (BASE/"chart.html").write_text(render())
