from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
DATA = HOME/"data"
OPENED = set()
PERMITTED = (HOME,Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve(),Path("/usr/share"),Path("/etc").resolve(),Path("/dev"))


def restrict(event, args):
    if event.startswith(("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn")):
        raise PermissionError(event)
    if event != "open" or not isinstance(args[0], (bytes,str)):
        return
    target = Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
    if target.is_relative_to(DATA):
        if args[1] and any(flag in args[1] for flag in "wax+"):
            raise PermissionError(target)
        OPENED.add(str(target.relative_to(HOME)))
    elif not any(target.is_relative_to(p) for p in PERMITTED):
        raise PermissionError(target)


def dated_wind(at, model):
    if at != cutoff or model not in ("gfs","gefs"):
        raise ValueError((at,model))
    date = datetime.fromtimestamp(at,timezone.utc)
    cycle = 12 if model=="gfs" else 6
    issued = date.replace(hour=cycle)
    when = date.replace(hour=0)-timedelta(days=7)
    while when<issued:
        base = when.replace(hour=when.hour-when.hour%6)
        yield f"gfs_{base:%Y%m%d%H}_{when.hour%6:03d}.npz"
        when += timedelta(hours=3)
    for lead in range(0,259-cycle,6):
        yield f"{model}_{issued:%Y%m%d%H}_{lead:03d}.npz"


def run(method, past):
    from replay import baselines
    if method=="persistence":
        return baselines(past,cutoff,0)
    if len(past)==90:
        from predict import forecast
        return forecast(method)
    if method=="velocity":
        return baselines(past,cutoff,3)
    if method=="gps":
        from gps import gps,GPS
        names,values=gps(past,cutoff,GPS(neighbors=10))
        return dict(zip(names,values,strict=True))
    if method!="noon":
        raise ValueError(method)
    from current import prepare,assemble
    from ensemble import set_forecast,center
    fleet=prepare(past,cutoff)
    paths=set_forecast(fleet,False)
    return assemble(past,fleet,center(list(paths.values())))


if __name__=="__main__":
    sys.addaudithook(restrict)
    sys.path.insert(0,str(HOME))
    import tracks
    cutoff=tracks.CUTOFF=int(sys.argv[1])
    import weather
    weather.wind_files=dated_wind
    access={}
    for name in ("gps","velocity","persistence","noon"):
        OPENED.clear()
        past=tracks.load_tracks(tracks.TRAIN)
        if not past or any(tr.t[0]<cutoff-20*tracks.DAY or tr.t[-1]>=cutoff for tr in past.values()):
            raise ValueError("Outside observation window")
        if len(past)!=90 and not all(tracks.eligible(tr,cutoff) for tr in past.values()):
            raise ValueError("Ineligible drifter in smaller fleet")
        output=run(name,past)
        if output.keys()!=past.keys():
            raise ValueError("Drifter list changed")
        tracks.submit(output,name+".csv")
        access[name]=sorted(OPENED)
    Path("access.json").write_text(json.dumps(access,indent=2,sort_keys=True)+"\n")
