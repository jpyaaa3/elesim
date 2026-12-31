"""Public paired rear descent test on WQ/WE and the crossed sensor schedules."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import read, require, fingerprint, checked_path
from .go2_robust_acceptance_trials import rescore
from .go2_robust_clock_cross import PLAN, register as clocks
from .go2_robust_front_arc import compare
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check
from ..experiments.go2_repair_finish import RepairFinish, _tripod_margin
from ..experiments.go2_robust_rear_clock import RearClock
from ..experiments.go2_robust_routes import LandingLoads


def sources(folder):
    require(folder.name=='yr01','development only')
    parent=folder.parent/'zq03'
    report=read(parent/'checks/training.json')
    for case in read(checked_path(parent,'plans/zq03.json',PLAN)):
        if case['train_reserve'] or case['key'] not in ('WE','WQ'):
            continue
        rel='results/'+case['name']+'.npz'
        yield case,checked_path(parent,rel,report['files']['zq03/'+rel]),PLAN
    crossing=folder.parent/'yd01'
    _,cases=clocks(crossing)
    require(read(crossing/'plans/yd01.json')==cases,'wrong clock crossing')
    results=read(crossing/'checks/clock-cross.json')
    for case,row in zip(cases,results[4:],strict=True):
        yield case,checked_path(crossing,'results/'+case['name']+'.npz',row['sha256']),fingerprint(crossing/'plans/yd01.json')


def register(folder, stage=False):
    cases=[]
    for original,_,_ in sources(folder):
        base={k:v for k,v in original.items() if k not in ('train_slot','train_block','train_reserve','train_budget')}
        require(base['guarded_landing'] and base['event_stop']['mode']=='transfer'
                and base['cmd'][0]>.0 and base['robust']['mode']=='context','wrong route')
        cases.append(dict(base,split='development',name='descent-'+base['name']))
    sha,={c['robust']['sha256'] for c in cases}
    if stage:
        shutil.copyfile(checked_path(folder.parent/'zq03','plans/initial.npz',sha),folder/'plans/initial.npz')
    checked_path(folder,'plans/initial.npz',sha)
    return cases


def support(s,a,leg):
    keep=np.arange(4)!=leg
    triangle=s.feet[0,keep,:2]
    loads=s.loads[0,keep]
    if loads.min()<=5.:
        return None
    yaw=a.attitude[2]
    center=s.pos[0,:2]+.01*np.array([np.cos(yaw),np.sin(yaw)])
    future=center+.005*a.front_ticks*s.world_velocity[0,:2]
    height=s.pos[0,2]-s.feet[0,keep,2].mean()
    return dict(pressure_mm=float(1000*(_tripod_margin(triangle,(loads/loads.sum())@triangle)-.008)),
                dynamic_mm=float(1000*(_tripod_margin(triangle,future)+.25*height)))


def reconstruct(z,stand,original):
    c=json.loads(str(z['case']))
    n=c['n']
    controls=[cls(stand,z['stand'],c['event_stop']) for cls in (RepairFinish,RearClock)]
    for obj in controls:
        obj.swing_speed=c['turn_swing_speed']
        obj.landing_loads=LandingLoads(impact_decay=c['impact_decay'])
    a,b=controls
    actual=a if original else b
    effect=None
    history=[]
    for k in range(n+24,len(z['write'])):
        x=z['robust_feedback'][k]
        imu=int(z['rl_clock'][k,3])
        rpy=x[None,3:6]
        s=SimpleNamespace(rpy=rpy,rot=Rotation.from_euler('xyz',rpy).inv(),
                          pos=z['rows'][imu:imu+1,1:4].astype(np.float32),
                          world_velocity=x[None,6:9].astype(np.float32),
                          omega=x[None,9:12],loads=x[None,12:16].astype(np.float32),
                          q=x[None,16:28].astype(np.float32),dq=x[None,28:40].astype(np.float32),
                          feet=x[40:].reshape(1,4,3))
        goals=[]
        for obj in controls:
            obj.landing_loads.observe(k,int(z['rl_clock'][k,1]),s.loads[0])
            goals.append(obj.command(s,np.zeros(12)))
        if goals[0] is None:
            continue
        require(a.phase==b.phase==z['robust_phase'][k],'unexpected position clock')
        if actual.age>=6:
            np.testing.assert_allclose(goals[0 if original else 1],z['robust_targets'][k,26:38],atol=2.e-5,rtol=0.)
        if effect is None and np.any(goals[1]!=goals[0]):
            require(not a.done and a.leg>=2 and a.step==a.swing_ticks//2,'early change')
            effect=dict(tick=k,leg=a.leg,step=a.step,delta=(goals[1]-goals[0]).tolist())
        if not a.done and a.leg in (2,3):
            history.append(dict(tick=k-n,phase=a.phase,margin=support(s,a,3-a.leg)))
        if a.done:
            if a.done[0]>=2:
                history.append(dict(tick=k-n,phase=a.phase,margin=support(s,a,3-a.done[0])))
            break
    return effect,history[-3:]


def metrics(z,path,c,stand,folder,digest,original):
    expected=dict(c,boot=True)
    if c['split']=='train':
        expected['training_limit']=c['n']+220
    require(str(z['plan_hash'])==digest,'wrong plan')
    issues=_check(z,expected,learned=True)['issues']
    err=replay(z,expected,folder/'plans/initial.npz',stand['feet'])
    score=rescore(path,c,stand,'training')
    effect,hist=reconstruct(z,stand,original)
    r=z['rows'][c['n']:]
    return dict(sha=fingerprint(path),effect=effect,history=hist,issues=issues,replay=err,
                passed=score['status']=='PASS' and not issues,reason=score['reason'],
                peak_mm=score.get('brake_peak_mm'),slip_mm=score.get('brake_slip_mm'),
                tilt=float(abs(r[:,4:6]).max()),stand=score.get('stable_tick'))


def audit(folder,preview):
    plan=folder/'plans/yr01.json'
    cases=register(folder)
    require(read(plan)==cases,'changed descent study')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as z:
        stand=dict(z)
    rows=[]
    for case,(c,path,digest) in zip(cases,sources(folder),strict=True):
        with np.load(path) as z:
            old=dict(z)
        row=dict(name=c['name'],key=c['key'],before=metrics(old,path,c,stand,folder,digest,True))
        if not preview:
            trial=folder/'results'/(case['name']+'.npz')
            with np.load(trial) as z:
                new=dict(z)
            compare(old,new,row['before']['effect'])
            row['after']=metrics(new,trial,case,stand,folder,fingerprint(plan),False)
        rows.append(row)
    return rows


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    data=audit(args.folder,args.preview)
    out=args.folder/'checks'/('preview.json' if args.preview else 'descent.json')
    out.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print(len(data),sum(bool(r['before']['effect']) for r in data))
