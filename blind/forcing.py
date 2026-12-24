from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
import sys

from protocol import DATES, FORCING, CODE, moment


def weather_jobs(date):
    start=moment(date)
    for model,cycle in (("gfs",12),("gefs",6)):
        issue=start.replace(hour=cycle)
        for step in range(0,259-cycle,6):
            yield "wind",(model,issue,step)
    issue=start.replace(hour=12)
    for i in range(1,31):
        for step in (0,3):
            yield "wind",("gfs",issue-timedelta(hours=6*i),step)
    for lead in range(-150,247,6):
        yield "waves",(issue+timedelta(hours=min(lead,0)),max(0,lead))


def sea_jobs(date):
    for d in (1,2,3):
        yield "sea",(moment(date).replace(hour=12)-timedelta(days=d),21,"ssh")


def path_for(job):
    group,args=job
    if group=="wind":
        model,cycle,step=args
        name=f"{model}_{cycle:%Y%m%d%H}_{step:03d}.npz"
    elif group=="waves":
        cycle,step=args
        name=f"wave_{cycle:%Y%m%d%H}_{step:03d}.npz"
    else:
        cycle,step,model=args
        name=f"{model}_{cycle:%Y%m%d}_{step:03d}.npz"
    return FORCING/group/name


def collect(job):
    import sea
    import waves
    import wind
    kind,args=job
    if path_for(job).exists():
        return
    {"wind":wind.retrieve,"waves":waves.collect,"sea":sea.collect}[kind](args)


def fetch(which):
    sys.path.insert(0,str(CODE))
    import sea
    import waves
    import wind
    wind.ROOT=FORCING/"wind"
    waves.DEST=FORCING/"waves"
    sea.DEST=FORCING/"sea"
    for path in (wind.ROOT,waves.DEST,sea.DEST):
        path.mkdir(parents=True, exist_ok=True)
    failures=[]
    for year in ("2023","2024"):
        sea.BASE=sea.BASE.rsplit("/",1)[0]+"/"+year
        dates=[d for d in DATES if d.startswith(year)]
        fn=sea_jobs if which=="sea" else weather_jobs
        jobs=[j for d in dates for j in fn(d) if not path_for(j).exists()]
        with ThreadPoolExecutor(max_workers=3 if which=="sea" else 5) as pool:
            pending={pool.submit(collect,j):j for j in jobs}
            for i,item in enumerate(as_completed(pending),1):
                key=path_for(pending[item]).name
                if item.exception():
                    print(key,str(item.exception())[:200],flush=True)
                    failures.append(key)
                if i%100==0 or i==len(jobs) or which=="sea":
                    print(year,i,len(jobs),len(failures),flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} missing files")


if __name__ == "__main__":
    fetch(sys.argv[1])
