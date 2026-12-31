"""Counterfactual CTS reflection for the two public AQ→WE restarts per seed."""
from pathlib import Path
import ast
import json
from . import go2_gen2_deadline_rail_mass as mass

TRIAL="common/workbench/research/experiments/go2_compound_trial.py"
d=mass.d
replace=mass.replace


def bind(base,sid):
    _,files=mass.prepare(base,sid,.5)
    rows=json.loads(files['panel.json'])
    original=mass.h.digest(rows)
    selected=[r for r in rows if r['key']=='AQ']
    d.require([r['name'] for r in selected]==['actor-rail-AQ-WE-WE','actor-rail-AQ-WQ-WE']
              and all(r['reflect_current'] for r in selected),'unexpected restart cases')
    files['panel.json']=json.dumps(selected,sort_keys=True,allow_nan=False)
    driver='go2_gen2_deadline_teacher_bench.py'
    text=replace(files[driver],original,mass.h.digest(selected)).replace('teacher1245','teacher1247')
    files[driver]=replace(text,'"WQ-WE-AE","WQ-AQ-AE",','')
    worker=files[d.TARGET]
    line=next(v for v in worker.splitlines() if v.startswith('FROZEN = '))
    pins=ast.literal_eval(line.split(' = ',1)[1])
    d.require(pins['rows']==list(map(mass.h.digest,rows)) and pins['panels']==[original],'invalid worker')
    pins.update(rows=list(map(mass.h.digest,selected)),panels=[mass.h.digest(selected)])
    files[d.TARGET]=replace(worker,line,'FROZEN = '+repr(pins))
    root=base/'v2-scholar1235'/f'dr{226100+sid}'
    meta=d.metadata(root,d.spec(f'{sid}h0'))
    d.require(d.pin(root/TRIAL)==meta['files'][TRIAL],'different reflected route')
    # A discrete route contrast only. Avoid mixing the CTS history of the two branches.
    files['trial.py']=replace((root/TRIAL).read_text(),
        'if rear_ready and u[0]>0 and not u[1] and u[2]:',
        'if u[0]>0 and not u[1] and u[2]:')
    launch=files['rail_capture.py'].replace('teacher1245','teacher1247').replace('v2-mass1245','v2-mirror1247')
    launch=replace(launch,'["v2-teacher1235"+sid+"h0"]','["v2-mass1245"+sid]')
    launch=replace(launch,'for src,rel in ((',f'for src,rel in (("{TRIAL}","trial.py"),(')
    launch=replace(launch,'path={',f'path={{"{TRIAL}":kit/"trial.py",')
    files['rail_capture.py']=replace(launch,'len(names)==4','len(names)==2')
    for name,body in files.items():
        if name.endswith('.py'):
            compile(body,name,'exec')
    return f'v2-mirror1247{sid}',files


if __name__=='__main__':
    import sys
    base=Path(sys.argv[1])
    for sid in (1,2):
        label,files=bind(base,sid)
        folder=base/label
        folder.mkdir()
        for path,body in files.items():
            (folder/path).write_text(body)
        marks=''.join(f'{d.pin(folder/p)}  {p}\n' for p in sorted(files))
        (folder/'files.sha256').write_text(marks)
        print(label,d.pin(folder/'files.sha256'))
