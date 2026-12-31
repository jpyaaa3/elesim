"""Pre-register distinct physical inputs for the second Go2 study, independent of weights."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .go2_compound_matrix import KEYS, velocity

# No reuse of F, selection, development or first-study training friction values.
EXTERNAL = ((.941,354),(.968,358),(.989,372),(1.016,368),(1.044,380))


def novel(base):
    for i,(mu,n) in enumerate(EXTERNAL):
        for key in KEYS:
            yield dict(group='F',key=key,mu=mu,n=n,seed=1216200+i,cmd=velocity(key).tolist(),
                       condition=f'N{i}-{key}')
    for row in base:
        if row['path']!='D0' or row['group'] in ('F','R'):
            continue
        group,key=row['group'],row['key']
        c={k:v for k,v in row.items() if k not in ('path','name','boot','film','finish','scales')}
        c.update(condition='N-'+row['name'].replace('D0-',''),mu=.987)
        if group=='T':
            if row['name'][1:3] not in ('04','16'):
                continue
            c.update(switch=[[k+1,v] for k,v in c['switch']],n=c['n']+1)
        if group=='flip':
            c.update(switch=[[k+9,v] for k,v in c['switch']],n=c['n']+9)
        if group=='V':
            c['cmd']=[float(v*f) for v,f in zip(c['cmd'],(.974,.974,1.061))]
        if group in ('H','P','X'):
            if key not in ('WQ','DE'):
                continue
            c['n']=376
            c['mu']=row['mu'] if row['mu']!=1 else .982
            c['noise_seed']+=3100
            c['seed']+=3100
            if c.get('push'): c['push']=.46
            if c.get('gyro_sigma'): c['gyro_sigma']=.011
            if c.get('gain',1.)!=1.: c['gain']=.962
        yield c
    seen=set()
    for row in base:
        if row['path']!='RHome' or row['key'] in seen:
            continue
        k=row['key']
        seen.add(k)
        yield dict({a:b for a,b in row.items() if a not in ('path','name','boot','film','historical')},
                   mu=.983,condition='N-R-'+k)


def make(base):
    new=list(novel(base))
    expected=dict(F=40,T=32,V=24,R=14,boot=8,flip=8,H=8,P=12,X=4)
    if Counter(x['group'] for x in new)!=expected or len({x['condition'] for x in new})!=len(new):
        raise ValueError('Invalid independent condition inventory')
    return dict(conditions=new,counts=expected,pivot=[dict(mu=mu,motion=motion,seed=seed)
                  for mu,motion in [(1.035,809),(.965,825)] for seed in (45,46)],
                handover=[dict(key=k,seed=1216401,edges=t,n=450,mu=.981)
                  for t in ([211,321],[211,266,321,376]) for k in ('WQ','SE')],
                # These represent requests, not authorized policy choices.
                manual=dict(short_s=.75,long_s=16.,shift_s=5.,chain=['WD','Stand','WA']),
                d100=dict(position=[.92,0.,.55],hold_s=5.,home_gait=[False,True]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    data=make(json.loads(args.prior.read_text()))
    output=json.dumps(data,sort_keys=True,indent=1)+'\n'
    if args.dest.exists() and args.dest.read_text()!=output:
        raise ValueError('Refuse to change registered inputs')
    args.dest.write_text(output)
    print(data['counts'],sha256(output.encode()).hexdigest())


if __name__=='__main__':
    main()
