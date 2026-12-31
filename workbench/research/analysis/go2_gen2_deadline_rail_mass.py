"""Rescore 1244/1245 and compare the matched 1236 high-load trajectory."""
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import go2_gen2_deadline_rail_crossover as rail
from ..support import go2_gen2_deadline_rail_mass as setup
from .go2_gen2_deadline_transfer_pairs import require, contents

d, judge, h = rail.d, rail.judge, setup.h


def signals(x):
    require(x.shape[1] == 59 and len(x) > 180 and np.isfinite(x[:180]).all(), 'short motion')
    rows = x[:180]
    rel = rows[:,44:56].reshape(-1,4,3)-rows[:,None,1:4]
    y = np.deg2rad(rows[:,6:7])
    a,b,c = rel.transpose(2,0,1)
    local = np.stack([a*np.cos(y)+b*np.sin(y), b*np.cos(y)-a*np.sin(y), c],axis=2)
    return local*1000,rows[:,5]


def estimate(low, middle, high):
    def error(x,y):
        return dict(foot_mm=float(np.sqrt(np.mean(np.sum((x[0]-y[0])**2,axis=2)))),
                    pitch_deg=float(np.sqrt(np.mean((x[1]-y[1])**2))))
    a,b,c=map(signals,(low,middle,high))
    return dict(empty=error(a,b),heavy=error(c,b),blend=error(tuple((x+y)/2 for x,y in zip(a,c)),b))


def replay(base, sid, mass, *, mirrored=False, late_hind=False, post_contact=False, overlap=False):
    require(sum((mirrored,late_hind,post_contact,overlap))<=1, "only one intervention")
    if mirrored or late_hind or post_contact or overlap:
        if mirrored:
            from ..support import go2_gen2_deadline_restart_mirror as contrast
        elif overlap:
            from ..support import go2_gen2_deadline_hind_overlap as contrast
        elif post_contact:
            from ..support import go2_gen2_deadline_post_contact as contrast
        else:
            from ..support import go2_gen2_deadline_late_hind as contrast
        require(mass==.5, "incorrect contrast panel")
        label,files=contrast.bind(base,sid)
    else:
        label,files=setup.prepare(base,sid,mass)
    kit,seed,job,top,meta,batch,plan,names=archive(base,sid,label,files)
    reference=d.read(base/f'v2-rail1236{sid}/panel.json')
    if mirrored or late_hind or post_contact or overlap:
        meta['files'][contrast.TRIAL]=d.pin(kit/'trial.py')
        reference=[r for r in reference if r['key']=='AQ']
    result=[]
    for row,prior in zip(batch,reference,strict=True):
        name=row['name']
        data,proof=rail.result._capture(top,meta,job,plan,name,names)
        if not result:
            require(d.read(kit/'collection.json')==dict(receipt=proof,training=False,promote=False),'wrong receipt')
        require(h._fixed(row)==h._fixed(prior) and row==setup.convert(prior,mass),'schedule mismatch')
        case=dict(row,boot=True)
        with np.load(BytesIO(data),allow_pickle=False) as z:
            require(h.digest(judge.metadata(z,'case'))==h.digest(case) and str(z['plan_hash'])==proof['plan']
                    and str(z['rl_checkpoint'])==setup.bench.V10[seed] and int(z['rl_updates'])==10
                    and judge.metadata(z,'solver_meta')=={} and not z['history0'].any() and not z['prep'].any(),
                    'wrong policy or initial state')
            # Check actual targets against the original approved 1 kg path, including the dwell.
            a=SimpleNamespace(arm=h.frozen._targets(h.frozen.original(prior)),command=rail.rail.source.commanded(prior,860))
            plant=judge.physical(SimpleNamespace(a=a,d2=case),z)
            require(plant['arm']['payload_kg']==mass,'unexpected object mass')
            m=judge.motion.gates.score(case,z)
            x=z['rows']
            common=judge.motion.score(case,x,str(z['fault']),stages=z['stages'],evidence=z)
            judge.motion.crosscheck(common,m)
            result.append(dict(name=name,seed=seed,plant=plant,receipt=proof,ticks=len(x)-1,
                               passed=m['passed'],balance=m['balance'],command=m['command'],
                               functional=common['stop']['functional']['ok'],fault=str(z['fault']),
                               events=m['violations'],stops=rail.releases(x)))
    return result


def departure_observation(warm):
    """Stationary flat-ground diagnostic only. Fail closed on dynamic starts."""
    if warm.shape!=(120,52) or not np.isfinite(warm).all():
        raise ValueError("bad trim history")
    f=warm[-20:,6:10]
    total=f.sum(axis=1)
    if (np.min(f)<=5 or np.max(np.linalg.norm(warm[-20:,10:13],axis=1))>.01
            or np.max(np.linalg.norm(warm[-20:,13:16],axis=1))>.03
            or np.ptp(total)>1.):
        return None
    rear=float(f[:,2:].sum()/f.sum())
    return dict(rear=rear,rear_ready=bool(f[:,2:].sum()>=.32*f.sum()),
                vertical_n=float(total.mean()))


def load_weight(empty, observed, heavy):
    """Only within two supported force references. Never extrapolate."""
    if any(entry is None for entry in (empty,observed,heavy)):
        return None
    lower,measured,upper=[entry['vertical_n'] for entry in (empty,observed,heavy)]
    if not all(np.isfinite([lower,measured,upper])) or not lower<=measured<=upper or upper-lower<=1.:
        return None
    return float((measured-lower)/(upper-lower))


def archive(base,sid,label,files):
    kit=base/label
    seed=226100+sid
    job='teacher'+label[-5:]+'d2h'
    root=base/'v2-scholar1235'/f'dr{seed}'
    top=base/'v2-raw1244'
    request=base/'v2-deadline968'/label
    status=d.read(request/'result.json')
    spec=rail.result._read(request/'job.json',status['request'])
    require(status['state']=='verified' and status['code']==0 and d.pin(kit/'review.ok')==status['review']
            and contents(kit/'run.rc').strip()==b'0' and spec['trials']==[job] and spec['gpu']==1
            and spec['uuid']==d.GPU and spec['pin']==d.pin(kit/'files.sha256'),'incomplete run')
    for name,body in files.items():
        require(contents(kit/name)==body.encode(),'changed frozen input '+name)
    batch=d.read(kit/'panel.json')
    plan='plans/d2h.json'
    meta=d.metadata(root,d.spec(f'{sid}h0'))
    meta['files'].update({plan:d.pin(kit/'panel.json'),'d2/'+d.TARGET:d.pin(kit/d.TARGET),
                          setup.CARRY:d.pin(kit/'carry.py')})
    names={r['name']+'.npz' for r in batch}
    rail.archived_files(kit,top,job,names)
    return kit,seed,job,top,meta,batch,plan,names


if __name__=='__main__':
    import sys
    base,sid,mass=sys.argv[1:]
    print(json.dumps(replay(Path(base),int(sid),float(mass)),sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
