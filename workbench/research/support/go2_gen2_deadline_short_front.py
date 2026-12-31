"""Public matched WQ contrast, same 240 ms taper end."""
import ast
import json
from pathlib import Path
from . import go2_gen2_deadline_surface_clock as clock

d,h,replace=clock.d,clock.h,clock.replace
TRIAL='common/workbench/research/experiments/go2_gen2_turn_support.py'
PATCH='''
        def prepare_release(self, s, **kwargs):
            super().prepare_release(s, **kwargs)
            yaw=s.rpy[0,2]
            axis=np.array([np.cos(yaw),np.sin(yaw)])
            reach=(s.feet[0,:2,:2]-s.pos[0,:2])@axis
            if (self.variant=="transfer" and self.verify_departure and self.departing is not None
                    and s.loads[0].min()>5. and s.world_velocity[0,:2]@axis>=.50
                    and abs(s.omega[0,2])>.25 and reach.min()<.5*.193):
                self.soft_taper=True
'''


def bind(base,sid):
    _,files=clock.bind(base,sid)
    old=json.loads(files['panel.json'])
    rows=old[:2]
    request=next(r for r in d.read(base/f'v2-control1206{sid}0/scores.json')['records']['parent'].values()
                 if r['key']=='WQ' and r['arm']['mode']=='H')
    with clock.source(base/'v2-raw1206',request) as z:
        original=json.loads(str(z['case']))
    original.pop('boot')
    rows.append(dict(original,deadline_trial=rows[0]['deadline_trial'],name='actor-clock-WQ-boundary-188'))
    d.require(all(r['key']=='WQ' and h.frozen.original(r)==h.frozen.original(original) for r in rows),'wrong trial')
    files['panel.json']=json.dumps(rows,sort_keys=True,allow_nan=False)
    key='go2_gen2_deadline_teacher_bench.py'
    text=replace(files[key],h.digest(old),h.digest(rows)).replace('teacher1251','teacher1253')
    line=next(v for v in text.splitlines() if 'actor-clock' in v or 'names = [\'clock-' in v)
    files[key]=replace(text,line,'        names = '+repr([r['name'][6:] for r in rows]))
    line=next(v for v in files[d.TARGET].splitlines() if v.startswith('FROZEN = '))
    pins=ast.literal_eval(line.split(' = ',1)[1])
    pins.update(rows=list(map(h.digest,rows)),panels=[h.digest(rows)])
    files[d.TARGET]=replace(files[d.TARGET],line,'FROZEN = '+repr(pins))
    root=base/'v2-scholar1235'/f'dr{226100+sid}'
    d.require(d.pin(root/TRIAL)==d.metadata(root,d.spec(f'{sid}h0'))['files'][TRIAL],'unexpected controller')
    marker='    class SupportedTurn(parent):'
    files['trial.py']=replace((root/TRIAL).read_text(),marker,marker+PATCH)
    text=files['rail_capture.py'].replace('teacher1251','teacher1253').replace('v2-clock1251','v2-reach1253')
    text=replace(text,'["v2-teacher1235"+sid+"h0"]','["v2-clock1251"+sid]')
    text=replace(text,'for src,rel in ((',f'for src,rel in (("{TRIAL}","trial.py"),(')
    text=replace(text,'path={',f'path={{"{TRIAL}":kit/"trial.py",')
    files['rail_capture.py']=replace(text,'len(names)==5','len(names)==3')
    for name,body in files.items():
        if name.endswith('.py'):
            compile(body,name,'exec')
    return f'v2-reach1253{sid}',files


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
