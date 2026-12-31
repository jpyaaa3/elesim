"""Extract only stable, unsaturated windows from measured MPPI walking.

Never used by inference. The file exported to a trainer contains aggregate
kinematics, contact and load descriptors only, indexed by external command.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .go2_repair_reward import descriptor, speeds
else:
    from go2_repair_reward import descriptor, speeds


def windows(file):
    with np.load(file,allow_pickle=False) as z:
        c=json.loads(str(z['case']))
        if c['path']!='A' or not c['name'].startswith('teach-'):
            raise ValueError('Teacher requires a development MPPI trajectory')
        w,m,r=z['write'],z['motor'],z['rows']
        src=z['source']
        settings=json.loads(str(z['solver_meta']))
        if (settings['samples'],settings['iterations'],settings['horizon'],settings['dt'])!=(4096,4,12,.02):
            raise ValueError('Unexpected teacher budget')
        if (str(z['fault']) or len(r)!=c['n']+221 or np.any(r[:,7:9]) or
                not np.isfinite(r).all() or not np.isfinite(m).all() or
                m.shape!=(len(w),36) or abs(r[:,4:6]).max()>10):
            yield None,'episode_failure'
            return
    v=speeds(r)
    for a in range(100,c['n']-49,10):
        b=a+50
        cmd=r[a,56:59]
        active=cmd!=0
        if not active.any() or np.any(r[a-50:b,56:59]!=cmd):
            yield None,'transition'
        elif (np.any(w[a:b,0]!=1) or np.any(w[a:b,1]!=0) or np.any(src[a:b,0]!=1)
              or np.any(src[a:b,4]<0) or np.any(src[a:b,-1]) or w[b-1,5]==w[a,5]):
            yield None,'ownership'
        # The post-control buffer includes stance damping. It can legitimately
        # differ from raw effort without clipping either torque.
        elif (np.maximum(abs(m[a:b,:12]),abs(m[a:b,12:24]))>=m[a:b,24:]-1.e-7).any():
            yield None,'saturation'
        elif np.any(abs(v[a:b].mean(0)[active]/cmd[active]-1.)>.1) or (
                not active[2] and abs(v[a:b,2]).mean()>.08):
            yield None,'speed'
        else:
            # Keep the same duration as the learner, inside verified windows.
            key=','.join(f'{x:.4f}' if x else '0' for x in cmd)
            yield (key,a,b,descriptor(r[a+15:a+36])),'pass'


def build(files,output):
    contacts=defaultdict(list)
    summary={}
    for f in files:
        count=Counter()
        accepted=[]
        for item,reason in windows(f):
            count[reason]+=1
            if item:
                key,a,b,desc=item
                accepted.append([key,a,b])
                contacts[key].append(desc)
        summary[f.name]=dict(sha256=sha256(f.read_bytes()).hexdigest(),counts=count,windows=accepted)
    avg={}
    for key,all_desc in contacts.items():
        matrix=np.stack(all_desc)
        values=np.median(matrix,axis=0)
        reach=matrix[:,4]
        if np.any(reach):
            values[4]=np.median(reach[reach>0])
        avg[key]=values.tolist()
    output.mkdir(parents=True,exist_ok=True)
    (output/'teacher-audit.json').write_text(json.dumps(summary,indent=1))
    (output/'teacher.json').write_text(json.dumps(avg,indent=1,allow_nan=False))
    print({key:len(v) for key,v in contacts.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    build(sorted((args.root/'results').glob('teach-*.npz')),args.root/'checks')
