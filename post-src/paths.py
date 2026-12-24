import csv
import json
import os
import sys
from pathlib import Path

for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

root=Path(__file__).resolve().parents[1]
run=root/'clean2021'
case=run/'challenge'
spot='SPOT-1249'
name=json.loads((run/'ids.json').read_text())[spot]
origin=np.array([29.22225,-34.27615])
scale=np.array([111.195,111.195*np.cos(np.radians(origin[0]))])

def xy(track):
    return ((np.asarray(track)-origin)*scale)[...,::-1].round(2).tolist()

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def check(model,points):
    saved=[r for r in rows(run/'predictions'/model/'contest/point.csv') if r['buoy']==name]
    reference=np.array([[float(r['latitude']),float(r['longitude'])] for r in saved])
    np.testing.assert_allclose(reference,points,rtol=0,atol=0.00000051)
    print(model,len(reference),'checkpoints matched',flush=True)
    graded=[r for r in rows(run/'results'/f'{model}_checkpoints.csv') if r['spotterId']==spot]
    return dict(pins=xy([[float(r['forecast_lat']),float(r['forecast_lon'])] for r in graded]),errors=[round(float(r['km']),2) for r in graded])

def load_model(model,changes):
    folder=run/'frozen'/model
    sys.path.insert(0,str(folder))
    path=folder/'predict.py'
    source=path.read_text()
    for old,new in changes:
        assert source.count(old)==1
        source=source.replace(old,new)
    context=dict(__file__=str(path),__name__=model,paths=[],name=name)
    exec(compile(source,str(path),'exec'),context)
    context["name"]=name
    return context

def astra():
    m=load_model('astra',[
        ('increments = []','increments = []; steps = []'),
        ('increments.append(delta.mean(axis=1))','steps.append(delta); increments.append(delta.mean(axis=1))'),
        ('return central + lead','paths.append(central[:,None,:] + geographic(np.concatenate(steps,axis=2).cumsum(2),mid[:,None,:].imag)); return central + lead')])
    cutoff,names,tracks,targets=m['read_case'](case)
    group,index=divmod(names.index(name),48)
    result=m['predict'](tracks[group*48:group*48+48],m['Weather'](case/'forcing',cutoff),m['Ocean'](case/'forcing',cutoff),sorted({r[2] for r in targets}))[index]
    info=check('astra',np.column_stack([result.imag,result.real]))
    probes=np.concatenate([block[index,:,1::2] for block in m['paths']])
    assert probes.shape==(36,40)
    with (root/'post-src/astra-paths.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['path','model','hour','latitude','longitude','shown'])
        for i,path in enumerate(probes):
            for j,z in enumerate(path):
                writer.writerow([i+1,i//12+1,6*(j+1),round(z.imag,8),round(z.real,8),True])
    return dict(**info,paths=xy(np.stack([probes.imag,probes.real],axis=2)))

def opus():
    m=load_model('opus',[
        ('if not leads[buoy]:','if order[buoy]!=name or not leads[buoy]:'),
        ('order = moving + rest','global order; order = moving + rest'),
        ('places = None if cloud','if buoy == name: paths.append(cloud)\n            places = None if cloud')])
    def record(frame,event,arg):
        if event=='return' and frame.f_code==m['ensemble'].__code__:
            tracks.append(frame.f_locals['seen'][-40:].copy().transpose(1,0,2))
    tracks=[]
    sys.setprofile(record)
    predictions=m['forecast'](case,json.loads((run/'frozen/opus/parameters.json').read_text()))
    sys.setprofile(None)
    info=check('opus',[[lat,lon] for b,d,lat,lon in predictions if b==name])
    samples=np.concatenate(tracks)
    assert samples.shape==(2000,40,2)
    np.testing.assert_allclose(samples[:,7::8],m['paths'][0])
    with (root/'post-src/opus-paths.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['path','model','hour','latitude','longitude','shown'])
        for i,path in enumerate(samples):
            for j,(lat,lon) in enumerate(path):
                writer.writerow([i+1,i//1000+1,6*(j+1),round(lat,8),round(lon,8),i%25==0])
    return dict(**info,paths=xy(samples[::25]))

def observed():
    cutoff=int((case/'cutoff.txt').read_text())
    fixes=sorted((float(r['epoch [s]']),float(r['latitude']),float(r['longitude'])) for r in rows(root/'data/competition.csv') if r['spotterId']==spot)
    t,y,x=np.array(fixes).T
    steps=cutoff+np.arange(1,41)*21600
    track=np.column_stack([np.interp(steps,t,y),np.interp(steps,t,x)])
    for i,r in enumerate(r for r in rows(run/'results/opus_checkpoints.csv') if r['spotterId']==spot):
        track[i*8+7]=[float(r['actual_lat']),float(r['actual_lon'])]
    return xy(track)

data=dict(astra=astra(),opus=opus(),actual=observed())
(root/'post-src/paths.json').write_text(json.dumps(data,separators=(',',':')))
