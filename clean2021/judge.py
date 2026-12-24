from prepare import root, rooms, r, fingerprint
from bench import run, score
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import json, sys, shutil, secrets, time
import pandas as pd

test=r.MATCH/'store/test'
dates=json.loads((r.MATCH/'record/draw.json').read_text())['dates']
models={'astra':'ocean-a','opus':'ocean-b'}
python=rooms/'judge/.venv/bin/python'
digest=r.freeze.digest
inputs=root/'challenge'
frozen=root/'frozen'
out=root/'predictions'
scorers=['replay.py','independent.py','evaluate.py','bench/score.py','bench/plan.json','bench/run.py','replay_builds.py','clean2021/judge.py','clean2021/brief.txt','clean2021/judge.lock','tracks.py','bench/draw.py','clean2021/prepare.py']

def save(path,data):
    with path.open('x') as file:
        json.dump(data,file,sort_keys=True,indent=2)
        file.write('\n')
    print(path.name,digest(path),flush=True)

def prepare():
    info=r.prepare(inputs)
    assert info['input_fingerprint']==json.loads((r.MATCH/'replay2021/manifest.json').read_text())['input_fingerprint']
    del info['builds']
    names={k:'b'+secrets.token_hex(6) for k in pd.read_csv(inputs/'targets.csv').buoy.unique()}
    assert len(set(names.values()))==90
    for name in ['targets.csv','history.csv']:
        path=inputs/name
        t=pd.read_csv(path,dtype=str)
        t.buoy=t.buoy.map(names)
        assert t.buoy.notna().all()
        t.sort_values(['buoy','epoch']).to_csv(path,index=False)
    save(root/'ids.json',names)
    info.update(masked=fingerprint(inputs),kit=fingerprint(root/'kit'),files={p:digest(p) for p in scorers},mapping=digest(root/'ids.json'),dates=dates,winner=498,required=499,missing_day10=0,attempts=1,repeat_check=2,settings={'astra':'codex gpt-6.3-astra persistent','opus':'claudeAgent claude-opus-5-6 max'})
    save(root/'protocol.json',info)

def verify():
    info=json.loads((root/'protocol.json').read_text())
    assert info['files']=={p:digest(p) for p in scorers}
    assert info['masked']==fingerprint(inputs) and info['mapping']==digest(root/'ids.json')
    assert dates==info['dates'] and len(dates)==24
    assert info['kit']==fingerprint(root/'kit')

def lock():
    verify()
    for model,room in models.items():
        path=rooms/room
        for p in (root/'kit').rglob('*'):
            if p.is_file():assert digest(p)==digest(path/p.relative_to(root/'kit'))
        src=path/'submission'
        assert (src/'predict.py').is_file() and not any(p.is_symlink() for p in src.rglob('*'))
        shutil.copytree(src,frozen/model)
        assert fingerprint(frozen/model)==fingerprint(src)
    save(root/'builds.json',{m:fingerprint(frozen/m) for m in models})

def validate(file,source):
    frame=pd.read_csv(file)
    keys=['buoy','day']
    assert list(frame.columns)==keys+['latitude','longitude']
    assert score.usable(frame).all() and frame.longitude.abs().le(180).all()
    expected=pd.read_csv(source/'targets.csv')
    assert not frame.duplicated(keys).any() and sorted(zip(frame.buoy,frame.day))==sorted(zip(expected.buoy,expected.day))
    return frame

def predict(model,date):
    source=inputs if date=='contest' else test/date/'input'
    start=time.monotonic()
    dest=out/model/date
    with TemporaryDirectory() as tmp:
        repeat=Path(tmp)/'again'
        for folder in [dest,repeat]:
            status=run.run(frozen/model,source,folder,python,30)
            if status!=0:raise RuntimeError((model,date,status))
            validate(folder/'point.csv',source)
        h=digest(dest/'point.csv')
        match=h==digest(repeat/'point.csv')
    print(model,date,h,match,round(time.monotonic()-start,2),flush=True)
    if date=='contest':
        names={v:k for k,v in json.loads((root/'ids.json').read_text()).items()}
        for name in ['targets','point']:
            frame=pd.read_csv((source if name=='targets' else dest)/(name+'.csv'),dtype=str)
            frame.buoy=frame.buoy.map(names)
            frame.to_csv(dest/(name+'_ids.csv'),index=False)
        r.contest_file(dest/'point_ids.csv',dest/'targets_ids.csv',out/(model+'.csv'))
    return {'sha256':h,'identical':match,'seconds':time.monotonic()-start}

def forecast():
    verify()
    builds=json.loads((root/'builds.json').read_text())
    assert builds=={m:fingerprint(frozen/m) for m in models}
    records={}
    with ThreadPoolExecutor(2) as pool:
        for date in ['contest',*dates]:
            jobs={m:pool.submit(predict,m,date) for m in models}
            records[date]={m:j.result() for m,j in jobs.items()}
            if date=='contest':save(root/'contest-lock.json',{m:digest(out/(m+'.csv')) for m in models})
    assert builds=={m:fingerprint(frozen/m) for m in models}
    save(root/'forecasts.json',{'records':records,'hash':fingerprint(out)})

def grade():
    verify()
    record=json.loads((root/'forecasts.json').read_text())
    assert record['hash']==fingerprint(out)
    assert json.loads((root/'contest-lock.json').read_text())=={m:digest(out/(m+'.csv')) for m in models}
    for item in json.loads(Path('sources/origins.json').read_text())['local_copies']:
        assert digest(item['file'])==item['sha256']
    results=root/'results'
    results.mkdir()
    r.evaluate.FOLDER=out
    r.evaluate.OUTPUT=results
    observations=r.evaluate.observations()
    rows=[r.evaluate.score_model(m,*observations) for m in models]
    for i,label in enumerate(['scores','radius','daily']):
        table=pd.DataFrame([row[0] for row in rows] if not i else [x for row in rows for x in row[i]])
        table.to_csv(results/(label+'.csv'),index=False)
        print(table.to_string(index=False))
    entries={m:score.read_entry(out/m,dates,'point.csv') for m in models}
    summary,tables=score.evaluate(pd.read_csv(test/'cohort.csv'),pd.read_csv(test/'truth.csv'),entries)
    save(results/'secondary.json',summary)
    for m,t in tables.items():
        assert not t.imputed.any()
        print(m,summary['entries'][m]['skill'],score.darpa_points(t))
        t.to_csv(results/(m+'_secondary.csv'),index=False)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    {'prepare':prepare,'lock':lock,'forecast':forecast,'grade':grade}[sys.argv[1]]()
