import gzip
from datetime import datetime, timezone
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import evaluate
import replay
import wind
from tracks import CUTOFF,TRAIN,load_tracks
from bench.score import skill,darpa_points,DARPA_POINTS,DARPA_BANDS_KM

dest=root/'post/data'
dest.mkdir(exist_ok=True)
run=root/'clean2021'
test=root/'headtohead/store/test'
sources=root/'post-src'
history=load_tracks(TRAIN)
truth=evaluate.observations()[1]
replay_frames=[]
for model,total in [('astra',472),('opus',574),('dry_run',620),('straight_line',44),('stay_put',47)]:
    if model in ('astra','opus','dry_run'):
        folder,stem=(root/'results','noon') if model=='dry_run' else (run/'results',model)
        a=pd.read_csv(folder/f'{stem}_checkpoints.csv')
        missing=pd.read_csv(folder/f'{stem}_missing.csv')
        a=pd.concat([a,missing[['spotterId','day','forecast_lon','forecast_lat']]],ignore_index=True)
    else:
        pred=replay.baselines(history,CUTOFF,3 if model=='straight_line' else 0)
        a=replay.grade(truth,pred)
        missing=set(a.spotterId)-set(a.loc[a.day==10,'spotterId'])
        a=pd.concat([a,pd.DataFrame([dict(spotterId=b,day=10,forecast_lon=pred[b][-1].real,forecast_lat=pred[b][-1].imag) for b in sorted(missing)])],ignore_index=True)
    assert len(a)==440 and a.km.count()==427 and a.points.sum()==total
    a['points']=a.points.fillna(0).astype(int)
    a['method']=model
    a['observed']=a.km.notna()
    replay_frames.append(a[['method','spotterId','day','observed','forecast_lat','forecast_lon','actual_lat','actual_lon','km','points']])
results=pd.concat(replay_frames).sort_values(['spotterId','day','method'])
results.to_csv(dest/'replay-2021.csv',index=False,float_format='%.9f')
print(results.groupby('method').points.sum())
refs=pd.read_csv(root/'headtohead/record/result/checkpoints.csv')
still=refs[refs.entry=='persistence']
tests=[]
summary=[]
for model,total,target in [('astra',11506,29.50),('opus',11467,30.03),('straight_line',9552,-8.28),('stay_put',9788,0)]:
    if model in ('astra','opus'):
        a=pd.read_csv(run/'results'/f'{model}_secondary.csv')
    else:
        a=refs[refs.entry==('velocity' if model=='straight_line' else 'persistence')].copy()
    a=a.sort_values(['date','buoy','day'])
    assert len(a)==10660 and a.moving.sum()==10520 and a.date.nunique()==24
    a['method']=model
    e=a.km.where(a.scored).to_numpy().reshape(-1,5)
    alive=np.logical_and.accumulate(e<=32,axis=1)
    a['points']=(DARPA_POINTS[np.arange(5),np.searchsorted(DARPA_BANDS_KM,e,side='right')]*alive).ravel()
    value=skill(a[a.moving],still[still.moving])
    assert a.points.sum()==darpa_points(a)==total and round(value,2)==target
    print(model,total,value)
    for date,g in a.groupby('date'):
        m=g[g.moving]
        summary.append(dict(date=date,method=model,starts=g.buoy.nunique(),moving=m.buoy.nunique(),checks=g.scored.sum(),points=g.points.sum(),moving_points=m.points.sum(),skill=skill(m,still[still.moving & (still.date==date)])))
    tests.append(a.drop(columns=['entry'],errors='ignore'))
pd.DataFrame(summary).sort_values(['date','method']).to_csv(dest/'monthly-scores.csv',index=False,float_format='%.6f')
tests=pd.concat(tests).sort_values(['date','buoy','day','method'])
tests.to_csv(dest/'monthly-checkpoints.csv',index=False,float_format='%.9f')
with ZipFile(dest/'simulations.zip','w',ZIP_DEFLATED,compresslevel=9) as z:
    for method,count in [('astra',36),('opus',2000)]:
        f=sources/f'{method}-paths.csv'
        paths=pd.read_csv(f)
        assert len(paths)==count*40 and paths.path.nunique()==count
        assert paths.shown.sum()==(36 if method=='astra' else 80)*40
        z.write(f,f.name)
    z.write(sources/'paths.json','chart-km.json')
    z.writestr('SPOT-1249.csv',results[results.spotterId=='SPOT-1249'].to_csv(index=False))
with ZipFile(dest/'float-data.zip','w',ZIP_DEFLATED,compresslevel=9) as z:
    for f in ['replay-2021.csv','monthly-scores.csv','monthly-checkpoints.csv','zones.csv','indomain-zones.csv']:
        z.write(dest/f,f)
    with ZipFile(dest/'simulations.zip') as archive:
        for f in archive.namelist():
            z.writestr('SPOT-1249/'+f,archive.read(f))
    for f in ['daily-errors.csv','zone-sizes.csv','june-brief.txt','sandbox.py.txt']:
        z.write(root/'post/assets/results'/f,f)
    for f in ['plan.json','summary.json','contest.json','indomain-plan.json','indomain-summary.json']:
        z.write(root/'regions'/f,'regions/'+f)
    z.write(root/'headtohead/record/result/summary.json','monthly/headtohead-metrics.json')
    z.write(root/'data/competition.csv','2021/competition.csv')
    z.write(root/'research/endpoints/sofar_archive_dec2_1700_2300Z.csv','2021/sofar_archive_dec2_1700_2300Z.csv')
    z.write(root/'results/locked/noon.csv','2021/dry-run.csv')
    for model in ['astra','opus']:
        z.write(run/f'predictions/{model}/contest/point_ids.csv',f'2021/{model}-submitted.csv')
    for f in ['cohort.csv','truth.csv']:
        z.write(test/f,'monthly/'+f)
    z.write(run/'results/secondary.json','monthly/metrics.json')
    for f in ['daily.csv','scores.csv','radius.csv']:
        z.write(run/'results'/f,'2021/'+f)
    z.write(run/'builds.json','2021/builds.json')
    z.write(run/'contest-lock.json','2021/contest-lock.json')
    z.write(run/'challenge/history.csv','2021/history.csv')
    z.write(run/'ids.json','2021/ids.json')
    z.write(root/'bench/plan.json','monthly/plan.json')
    for path in sorted((run/'kit/dev').glob('*/truth.csv')):
        for file in [path,path.parent/'input/history.csv',path.parent/'input/targets.csv']:
            z.write(file,'practice/'+path.parent.name+'/'+file.name)
    catalog=[]
    for date,folder in [(p.name,p/'input') for p in sorted((run/'kit/dev').iterdir())]+[('2021-11-22',run/'challenge')]+[(date,test/date/'input') for date in sorted(tests.date.unique())]:
        for path in sorted((folder/'forcing').glob('*/*.npz')):
            with np.load(path) as record:
                time=datetime.fromtimestamp(int(record['issued'].item()),timezone.utc)
                lead=int(path.stem.split('_')[-1])
                if path.parent.name=='wind':
                    link=wind.address(path.stem.split('_')[0],time,lead)
                elif path.parent.name=='waves':
                    link=f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{time:%Y%m%d/%H}/wave/gridded/gfswave.t{time:%H}z.global.0p25.f{lead:03d}.grib2"
                else:
                    link='https://data.hycom.org/datasets/GLBy0.08/expt_93.0/data/hindcasts/2021/' if time.year==2021 else f'https://data.hycom.org/datasets/ESPC-D-V02/data/archive/{time.year}/'
                catalog.append([date,link,str(path.relative_to(folder)),*[int(record[key].item()) for key in ['issued','valid','published']],hashlib.sha256(path.read_bytes()).hexdigest()])
    index=pd.DataFrame(catalog,columns=['date','upstream_file_or_directory','file','issued_epoch','valid_epoch','published_epoch','sha256']).to_csv(index=False)
    z.writestr('forcing-index.csv',index)
    (dest/'forcing-index.csv').write_text(index)
    z.write(run/'kit/forcing.txt','forcing.txt')
    z.writestr('sources.csv','source,url,credit\nDARPA,https://www.darpa.mil/research/research-spotlights/ocean-of-things,Forecasting Floats in Turbulence\nSofar archive,https://doi.org/10.5281/zenodo.24084520,"J. Rabault, K.-F. Dagestad and G. Hope. Matched subset. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/"\nNOAA,https://osmc.noaa.gov/erddap/tabledap/OSMCV4_DUO_SURFACE_TRAJECTORY.html,NOAA OSMC drifting buoys\n')
    z.writestr('official-result.csv','winner,points,source\nChris Wasson,498,https://www.darpa.mil/news/2021/turbulence-challenge-winners\n')

with ZipFile(dest/'histories.zip','w',ZIP_DEFLATED,compresslevel=9) as z:
    for date in sorted(tests.date.unique()):
        for name in ['history.csv','targets.csv','cutoff.txt']:
            z.write(test/date/'input'/name,date+'/'+name)

(dest/'monthly-checkpoints.csv.gz').write_bytes(gzip.compress((dest/'monthly-checkpoints.csv').read_bytes(),mtime=0))
