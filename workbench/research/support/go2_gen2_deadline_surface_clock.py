"""Public 1 kg motion contrast. Same 1206 history, change surface or release time."""
from pathlib import Path
import ast
import json
from . import go2_gen2_deadline_rail_mass as mass
from ..analysis.go2_gen2_deadline_transfer_pairs import source

d,h,replace=mass.d,mass.h,mass.replace


def panel(base,sid):
    spec=base/f'v2-control1206{sid}0/scores.json'
    marks=(spec.parent/'review.ok').read_text().splitlines()
    d.require(any(s.split()[0]==d.pin(spec) and s.endswith('/scores.json') for s in marks),'unsigned score input')
    old=d.read(spec)['records']['parent']
    rows=[]
    for key in ('WQ','WE'):
        row,=[r for r in old.values() if r['key']==key and r['arm']['mode']=='H']
        with source(base/'v2-raw1206',row) as z:
            case=json.loads(str(z['case']))
        d.require(case.pop('boot') is True and case['split']=='screen' and case['robust']['sha256']==mass.bench.V10[226100+sid]
                  and case['gen2_carry']['expected']['payload']['mass_kg']==1.,'different public baseline')
        original=h.frozen.original(case)
        a,b,end=h.restart_clock(case)
        d.require(a==dict(WQ=188,WE=178)[key] and b==a+220,'different original pause')
        for surface,stop in [('flat',a),('boundary',180)]+([('flat',180)] if key=='WE' else []):
            floor=case['gen2_surface'] if surface=='boundary' else dict(normal=[1.,0.],offset_m=0.,before=.8,after=.8)
            meta=dict(case['deadline_trial'],group='rail',training_only=True,promote=False,execute=False)
            fresh=dict(case,deadline_trial=meta,name=f'actor-clock-{key}-{surface}-{stop}',gen2_surface=floor,
                       switch=[[stop,[0.,0.,0.]],[stop+220,case['switch'][1][1]]],n=end+stop-a)
            fresh['scene']=h.physical_id(fresh)
            d.require(h.frozen.original(fresh)==original and h.restart_clock(fresh)==(stop,stop+220,end+stop-a)
                      and h.criteria(case)==h.criteria(fresh)==h.RANDOM,'changed loaded trajectory')
            rows.append(fresh)
    h.frozen.carry.common_plant([h.frozen.original(x) for x in rows])
    return rows


def bind(base,sid):
    _,files=mass.prepare(base,sid,.5)
    old=json.loads(files['panel.json'])
    rows=panel(base,sid)
    files['panel.json']=json.dumps(rows,sort_keys=True,allow_nan=False)
    driver='go2_gen2_deadline_teacher_bench.py'
    text=replace(files[driver],h.digest(old),h.digest(rows)).replace('teacher1245','teacher1251')
    line=next(line for line in text.splitlines() if 'names = ["rail-"' in line)
    files[driver]=replace(text,line,'        names = '+repr([r['name'][6:] for r in rows]))
    worker=files[d.TARGET]
    line=next(v for v in worker.splitlines() if v.startswith('FROZEN = '))
    pins=ast.literal_eval(line.split(' = ',1)[1])
    pins.update(rows=list(map(h.digest,rows)),panels=[h.digest(rows)])
    files[d.TARGET]=replace(worker,line,'FROZEN = '+repr(pins))
    launch=files['rail_capture.py'].replace('teacher1245','teacher1251').replace('v2-mass1245','v2-clock1251')
    files['rail_capture.py']=replace(launch,'len(names)==4','len(names)==5')
    for name,body in files.items():
        if name.endswith('.py'):
            compile(body,name,'exec')
    return f'v2-clock1251{sid}',files


if __name__=='__main__':
    import sys
    base=Path(sys.argv[1])
    for sid in (1,2):
        label,files=bind(base,sid)
        folder=base/label
        folder.mkdir()
        for path,body in files.items():
            (folder/path).write_text(body)
        (folder/'files.sha256').write_text(''.join(f'{d.pin(folder/p)}  {p}\n' for p in sorted(files)))
        print(label,d.pin(folder/'files.sha256'))
