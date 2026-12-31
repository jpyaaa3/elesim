"""Replay the two-factor forefoot experiment on public DR training draws."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore, reference
from .go2_robust_phase_exposure import first
from .go2_robust_span import first_front, spacing
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check
from ..experiments.go2_robust_front_arc import MODES

# Both action signs of every observed >100 mm outward lateral step, plus
# one below threshold draw per seed. These are not new validation samples.
PARENTS={
    'ye01':('zq01','ffa0774d4c9d163c856450c300bfa83d3ec87a273f0bf33907e79bfb0f679718',
            (20,25,29,46,52)),
    'ye02':('zq03','21c88d6b010f87bfbb103aa300fc2eeb1896f3111ea806c2351abfe180ee334b',
            (4,8,18,27,38,49,52,56))}


def register(folder,stage=False):
    job,pin,slots=PARENTS[folder.name]
    parent=folder.parent/job
    original=read(checked_path(parent,'plans/'+job+'.json',pin))
    cases=[]
    for slot in slots:
        for c in original[2*slot:2*slot+2]:
            require(c['split']=='train' and c['key'][0] in 'AD' and c['suite']=='E2'
                    and abs(c['cmd'][1])>=c['lateral_limit'] and not c.get('lateral_support')
                    and not c['train_reserve'],'unexpected controller')
            base=deepcopy(c)
            for field in ('train_block','train_budget','train_slot','train_reserve'):
                del base[field]
            cases.extend(dict(base,name=mode+'-'+base['name'],split='development',front_study=mode)
                         for mode in MODES)
    sha,={row['robust']['sha256'] for row in cases}
    if stage:
        shutil.copyfile(checked_path(parent,'plans/initial.npz',sha),folder/'plans/initial.npz')
    checked_path(folder,'plans/initial.npz',sha)
    return cases


def predict(z,stand,n,mode,*,preview=False):
    """Reconstruct the fixed gait until the first altered command on the same inputs."""
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from ..experiments.go2_compound_finish import LoadedFinish
    from ..experiments.go2_robust_front_arc import FrontArc
    from ..experiments.go2_robust_routes import LandingLoads
    effect=None
    controls=[LoadedFinish(stand,z['stand']),FrontArc(stand,z['stand'],mode)]
    for obj in controls:
        obj.landing_loads=LandingLoads(impact_decay=json.loads(str(z['case']))['impact_decay'])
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
        a,b=controls
        if goals[0] is None:
            continue
        require(a.phase==z['robust_phase'][k]==b.phase,f'different placement clock {k} {a.phase} {z["robust_phase"][k]} {b.phase}')
        if any(leg<2 for leg in a.done):
            if effect is not None:
                i=effect['leg']
                t=effect['tick']-effect['step']
                old=z['robust_targets'][t:k+1,38+3*i:41+3*i]
                new=old.copy()
                for at,diff in shifts:
                    new[at-t]+=diff[3*i:3*i+3]
                def jump(y):
                    return float(np.max(abs(np.diff(y,axis=0))))
                effect['held_observation']=dict(before=jump(old),after=jump(new),
                                               late_before=jump(old[a.swing_ticks-2:]),
                                               late_after=jump(new[a.swing_ticks-2:]))
            return effect
        delta=goals[1]-goals[0]
        if np.any(delta):
            require(a.age>=6,'initial torque still active')
            np.testing.assert_allclose(goals[0],z['robust_targets'][k,26:38],atol=2.e-5,rtol=0)
            if effect is None:
                effect=dict(tick=k,step=a.step,leg=a.leg,dist=b.distance,delta=delta.tolist())
                if not preview:
                    return effect
                shifts=[]
            shifts.append((k,delta))
    return None


def compare(original, altered, effect):
    size=min(len(original['write']),len(altered['write']))
    def changed(key,length):
        return first(original[key][:length],altered[key][:length])
    tick=None if effect is None else effect['tick']
    require(changed('write',size)==changed('robust_targets',size)==tick,'unexpected first write')
    state=changed('rows',size+1)
    if tick is None:
        require(state is None and len(original['rows'])==len(altered['rows']),'control drift')
        return
    require(state==tick+1 and altered['write'][tick,1]==1,'missing next physics change')
    for key in ('rl_clock','arm_target','robust_feedback','domain_gyro_noise'):
        require(changed(key,tick+1) is None,'changed approach '+key)
    delta=altered['robust_targets'][tick]-original['robust_targets'][tick]
    require(not delta[:26].any(),'actor changed at first intervention')
    for k in (26,38):
        np.testing.assert_allclose(delta[k:k+12],effect['delta'],rtol=0.,atol=2.e-5)


def metrics(folder,path,c,stand,plan_hash,original):
    with np.load(path,allow_pickle=False) as raw:
        z=dict(raw)
    expected=dict(c,boot=True)
    if original:
        expected['training_limit']=c['n']+220
    require(str(z['plan_hash'])==plan_hash,'wrong plan')
    info=_check(z,expected,learned=True)
    err=replay(z,expected,folder/'plans/initial.npz',stand['feet'])
    score=rescore(path,c,stand,'training')
    n=c['n']
    r=z['rows'][n:]
    front=first_front(z,n,stand)
    ref=reference(z,c,stand)
    span=spacing(r,z['robust_phase'][n:],ref)
    values=dict(sha256=fingerprint(path),issues=info['issues'],replay=err,
                status=score['status'],reason=score['reason'],stand=score.get('stable_tick'),
                peak_mm=score.get('brake_peak_mm'),slip_mm=score.get('brake_slip_mm'),
                yaw_deg=score.get('brake_net_deg'),front=front,span=span,
                tilt_deg=float(abs(r[:,4:6]).max()))
    if front:
        leg=front['leg']
        a,b=front['start'],front['end']
        goal=z['robust_targets'][n+a:n+b+1,38+3*leg:41+3*leg]
        values.update(target_step_rad=float(abs(np.diff(goal,axis=0)).max()),
                      measured_rate=float(abs(r[a:b+1,32+leg:44:4]).max()),
                      peak_N=float(r[a:b+1,10+leg].max()))
    return z,values


def audit(folder):
    job,pin,slots=PARENTS[folder.name]
    parent=folder.parent/job
    source=read(checked_path(parent,'plans/'+job+'.json',pin))
    cases=register(folder)
    plan=folder/'plans'/(folder.name+'.json')
    require(read(plan)==cases,'changed study')
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as data:
        stand=dict(data)
    pins={name:sha for sha,name in (line.split() for line in
          (parent/'logs'/(job+'.outputs')).read_text().splitlines())}
    out=[]
    for slot in slots:
        for c in source[2*slot:2*slot+2]:
            rel='results/'+c['name']+'.npz'
            path=checked_path(parent,rel,pins[rel])
            z,baseline=metrics(folder,path,c,stand,pin,True)
            row=dict(name=c['name'],key=c['key'],baseline=baseline)
            for mode in MODES:
                trial=cases.pop(0)
                require(trial['name']==mode+'-'+c['name'],'plan order')
                effect=predict(z,stand,c['n'],mode)
                altered,data=metrics(folder,folder/'results'/(trial['name']+'.npz'),
                                     trial,stand,fingerprint(plan),False)
                compare(z,altered,effect)
                log=altered['front_log']
                require(len(log)>0 and np.isfinite(log).all() and log.shape[1]==8
                        and not np.any((log[:,5]>0)&(log[:,7]>0)), 'invalid controller trace')
                row[mode]=dict(data,effect=effect)
            out.append(row)
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder)
    (folder/'checks/front-arc.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for mode in ('baseline',*MODES):
        print(mode,sum(r[mode]['status']=='PASS' for r in rows),len(rows))
