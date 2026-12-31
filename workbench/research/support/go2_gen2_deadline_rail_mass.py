"""Bind only the public 1236 rail paths to matched unloaded and 500g assemblies."""
from pathlib import Path
import ast
import json
from hashlib import sha256
from . import go2_gen2_deadline_halfload as h
from . import go2_gen2_deadline_teacher_dispatch as d
from . import go2_gen2_deadline_teacher_bench as bench

CARRY = 'common/workbench/research/experiments/go2_gen2_carry.py'

def convert(row, mass):
    prior = row['gen2_carry']
    original = h.frozen.original(row)
    h.require(mass in (0., .5) and h._assembly(prior, 1.) == prior, 'unexpected source')
    if mass:
        cfg = h._assembly(prior, mass)
    else:
        xml, report = h.compose_urdf('0', 0.)
        cfg = dict(prior, robot_xml=xml.decode(), expected=report)
        h.require(h.frozen.carry.check_xml(h.MODEL.read_bytes(),cfg)==h.MODEL.read_bytes(), 'changed unloaded plant')
    donor = dict(original, gen2_carry=cfg)
    donor['scene'] = h.physical_id(donor)
    meta = row['deadline_trial']
    change = dict(meta, donor=h.digest(donor), source=dict(meta['source'],scene=donor['scene']))
    result = dict(row, gen2_carry=cfg, deadline_trial=change)
    result['scene'] = h.physical_id(result)
    h.require(h._fixed(row)==h._fixed(result) and h.frozen.original(result)==donor
              and result['scene']!=row['scene'], 'non-mass change')
    return result

def replace(s,a,b):
    h.require(s.count(a)==1, 'unrecognized binding '+a[:50])
    return s.replace(a,b)

def prepare(base,sid,mass):
    seed = 226100+sid
    n = 1244 if mass==0 else 1245
    kit = base/f'v2-rail1236{sid}'
    h.require(d.pin(kit/'panel.json')==bench.RAIL[seed], 'different 1236 panel')
    old = d.read(kit/'panel.json')
    rows = [convert(r,mass) for r in old]
    worker = (kit/d.TARGET).read_text()
    line = next(line for line in worker.splitlines() if line.startswith('FROZEN = '))
    pins = ast.literal_eval(line.split(' = ',1)[1])
    h.require(pins['rows']==list(map(h.digest,old)) and pins['panels']==[h.digest(old)],'panel mismatch')
    pins.update(rows=list(map(h.digest,rows)),panels=[h.digest(rows)])
    worker = replace(worker,line,'FROZEN = '+repr(pins))
    source = (base/'v2-scholar1235'/f'dr{seed}'/CARRY).read_text()
    if not mass:
        # This private copy accepts only the exact empty assembly for the zero arm of the study.
        source = replace(source,'(mode == "0" and (surface_probe or mass != 0))',
                         '(mode == "0" and (mass != 0 or report != '+repr(rows[0]['gen2_carry']['expected'])+
                         ' or report["source_sha256"] != report["model_sha256"]))')
    driver = (kit/'go2_gen2_deadline_teacher_bench.py').read_text()
    driver = replace(driver,'teacher123[4-9]','teacher'+str(n)).replace('teacher1236','teacher'+str(n))
    driver = replace(driver,bench.RAIL[seed],h.digest(rows))
    launch = (kit/'rail_capture.py').read_text().replace('teacher1236','teacher'+str(n)).replace('v2-rail1236','v2-mass'+str(n))
    launch = replace(launch,'for src,rel in ((plan,',f'for src,rel in (("{CARRY}","carry.py"),(plan,')
    launch = replace(launch,'path={plan:',f'path={{"{CARRY}":kit/"carry.py",plan:')
    files = {'carry.py':source, d.TARGET:worker, 'go2_gen2_deadline_teacher_bench.py':driver,
             'rail_capture.py':launch, 'run.sh':(kit/'run.sh').read_text(),
             'panel.json':json.dumps(rows,sort_keys=True,allow_nan=False)}
    for name,code in files.items():
        if name.endswith('.py'):
            compile(code,name,'exec')
    return f'v2-mass{n}{sid}',files

if __name__=='__main__':
    import sys
    base=Path(sys.argv[1])
    for mass in (0.,.5):
        for sid in (1,2):
            name,files=prepare(base,sid,mass)
            folder=base/name
            folder.mkdir(exist_ok=True)
            for path,body in files.items():
                dst=folder/path
                if dst.exists():
                    h.require(dst.read_text()==body,'changed frozen file')
                else:
                    dst.write_text(body)
            marks=''.join(f'{d.pin(folder/p)}  {p}\n' for p in sorted(files))
            assert not (folder/'files.sha256').exists() or (folder/'files.sha256').read_text()==marks
            (folder/'files.sha256').write_text(marks)
            print(name,d.pin(folder/'files.sha256'))
