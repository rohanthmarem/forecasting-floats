import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import BASE,DATES,LEADS,METHODS,RESULTS
from draw import render
from summarize import frames


def test_figure():
    html=(BASE/"chart.html").read_text()
    assert html==render()
    graph=json.loads(re.search('<script id="data" type="application/json">(.+?)</script>',html)[1])
    assert [v["id"] for v in graph["dates"]]==DATES
    score,detail=frames(RESULTS)
    scores=score[score["mode"]=="main"].set_index(["date","method"])
    details=detail[detail["mode"]=="main"].groupby(["date","method","day"])
    assert graph["reference"]==498 and graph["primary"]=="2023-11-22"
    for row in graph["dates"]:
        date=row["id"]
        if not row["count"]:
            assert date=="2024-02-23"
            continue
        for name in METHODS:
            expected=scores.loc[(date,name)]
            assert row["count"]==expected.selected
            total=0
            for day,values in zip(LEADS,row["scores"][name],strict=True):
                points,error,n=values
                group=details.get_group((date,name,day))
                total+=group.points.sum()
                assert total==points and group.verified.sum()==n
                assert error==round(group.km.median(),1)
            assert total==expected.points
