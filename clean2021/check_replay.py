from pathlib import Path
import hashlib
import json
import os
import sys
import csv

here=Path(__file__).resolve().parent
os.chdir(here.parent)
sys.path.insert(0,str(here.parent))
import independent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint(folder):
    return hashlib.sha256(''.join(f'{p.relative_to(folder).as_posix()}|{sha(p)}\n' for p in sorted(folder.rglob('*')) if p.is_file()).encode()).hexdigest()

def check(value):
    if not value:
        raise ValueError("Replay verification failed")

protocol=json.loads((here/'protocol.json').read_text())
check(sha(here/'protocol.json')=='17ead8d6daf66beb2cd6d7e6161ddd93a560a96d4cf4a37dc7b336b98ff213dd')
check(sha(here/'builds.json')=='6863682db8cfb9d2f8e1084a3091c08077790fa4d0f65c616bf3c665edd1f30b')
check(sha(here/'contest-lock.json')=='5c0addad01fbed0c8355f720bcd260da931c5baf2dc58817f01d5d6f796c1377')
check(sha(Path('independent.py'))==protocol['files']['independent.py'])
check(fingerprint(here/'challenge')==protocol['masked'])
check(sha(here/'ids.json')==protocol['mapping'])
ids=json.loads((here/'ids.json').read_text())
for m,digest in json.loads((here/'builds.json').read_text()).items():
    check(fingerprint(here/'frozen'/m)==digest)
    pred=here/'predictions'/(m+'.csv')
    check(sha(pred)==json.loads((here/'contest-lock.json').read_text())[m])
    with (here/'predictions'/m/'contest'/'point.csv').open() as f:
        raw={(v['buoy'],int(v['day'])):(float(v['latitude']),float(v['longitude'])%360) for v in csv.DictReader(f)}
    check(len(raw)==450)
    with pred.open() as f:
        for row in csv.DictReader(f):
            for i,k in enumerate(independent.LABELS,1):
                for axis,point in zip(('lat','lon'),raw[ids[row['spotterId']],2*i]):
                    check(abs(point-float(row[k+axis]))<0.00000501)
    awards=independent.score(pred)
    check(len(awards)==427)
    complete={key for key,d in awards if d==10}
    check(len(complete)==75)
    total=sum(p for km,p,active in awards.values())
    subtotal=sum(p for (key,d),(km,p,active) in awards.items() if key in complete)
    print(m,'verified',total,'margin',total-protocol['winner'],'complete tracks only',subtotal)
