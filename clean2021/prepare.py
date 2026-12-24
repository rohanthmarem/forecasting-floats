from pathlib import Path
import sys, shutil, json, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import replay_builds as r
from tracks import *
from replay import observe
from bench.draw import fingerprint

root=Path(__file__).resolve().parent
rooms=Path.home()/'.t3/scratch/ocean-holdout'
r.forcing.CACHE=r.ROOT/'data'
def create():
    base=root/'kit'
    base.mkdir(exist_ok=False)
    (base/'forcing.txt').write_text(r.package.FACTS.split('              GOFS')[0])
    shutil.copy('bench/run.py',base/'run.py')
    tracks=load_tracks(PRACTICE)
    for i in range(6,12):
        date=f'2021-06-{i:02}'
        at=r.package.cutoff_of(date)
        names={k:'b'+hashlib.sha256((date+k).encode()).hexdigest()[:10] for k in tracks}
        rows=[(names[k],t,z.imag,z.real) for k,tr in tracks.items() for t,z in zip(tr.t,tr.z) if at-20*DAY<=t<at]
        history=pd.DataFrame(rows,columns=['buoy','epoch','latitude','longitude']).sort_values(['buoy','epoch'])
        folder=base/'dev'/date
        r.package.write_input(folder/'input',date,history)
        truth=[]
        for k,tr in tracks.items():
            if not eligible(tr,at):continue
            for d in LEADS:
                z=observe(tr,at+d*DAY)
                if z is None:break
                truth.append((names[k],d,z.imag,z.real))
        pd.DataFrame(truth,columns=['buoy','day','latitude','longitude']).sort_values(['buoy','day']).to_csv(folder/'truth.csv',index=False)
        print(date,len(rows),len(truth),flush=True)
    for name in ['ocean-a','ocean-b']:
        dest=rooms/name
        shutil.copytree(base,dest,dirs_exist_ok=True)
        assert all((dest/p.relative_to(base)).read_bytes()==p.read_bytes() for p in base.rglob("*") if p.is_file())
    print(fingerprint(base))
if __name__=='__main__':create()
