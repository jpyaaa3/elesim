"""Read back physical loads in public calibration pairs, with and without solver hooks."""
import json
from pathlib import Path
import argparse
import numpy as np

from workbench.research.experiments.go2_gen2_physics import trajectory
from workbench.research.experiments.go2_gen2_wrench import audit_impulse, pulse
from workbench.tools.bench.evidence import digest, write_json
from workbench.tools.bench.runner import verify
from .go2_robust_acceptance_registry import require


def evaluate(z,case):
    profile=case['gen2_probe']
    q=trajectory(case)
    samples=z['arm_measured']
    axes=q[np.minimum(np.arange(len(samples)),300)]
    target=np.repeat(axes,[1,1,5,5],axis=1)
    require(np.array_equal(axes,z['arm_target']),"registered arm trajectory diverged")
    require(np.isfinite(samples).all() and samples.shape==target.shape,"invalid measured arm")
    ticks=len(samples)
    require(len(z['rows'])==ticks+1 and len(z['write'])==ticks,"missing physics step")
    motion=z["g2_motion"]
    require(motion.shape==(ticks,3) and np.array_equal(motion[:,0],np.arange(ticks)),"missing tick")
    info=dict(ticks=ticks, fault=str(z['fault']), moving_ticks=int(motion[:,1].sum()),
              q_span=np.ptp(samples,axis=0).tolist(), max_error=np.max(abs(samples-target),axis=0).tolist(),
              tracking_ok=bool(z['arm_tracking_ok']), contacts=len(z['domain_contacts']),
              actual_mass_kg=float(z['domain_mass']) if float(z['domain_mass']) > 0 else None, stand_tail=int(z['rows'][-100:,9].sum()))
    commands=json.loads(str(z['g2_wrench']))
    start=profile["pulse_tick"]
    if start is None:
        require(not commands and z['g2_applied'].size==0,'unexpected pulse')
        return info
    if len(commands)!=10:
        info['incomplete_pulse']=len(commands)
        return info
    require([c['tick'] for c in commands]==list(range(start,start+10)), "pulse schedule")
    require(np.allclose([c['force_world_n'] for c in commands],pulse([0,1,0],.3,10)), "pulse changed")
    measured=z['g2_applied'].copy()
    origin=z['g2_origin']
    require(origin.shape==(10,3) and measured.shape==(10,5 if profile['trace_substeps'] else 1,6),
            'wrong number of measurements')
    lever=np.array([c['com_world_m'] for c in commands])-origin
    measured[:,:,3:]-=np.cross(lever[:,None,:],measured[:,:,:3])
    request=np.array([c['force_world_n']+c['torque_world_nm'] for c in commands])
    info['max_input_error']=np.max(abs(measured[:,0,:]-request),axis=0).tolist()
    residual=z['g2_cleared']
    require(residual.shape==(10,6) and np.isfinite(residual).all(),'missing post-step signal')
    info['max_uncleared']=float(np.max(abs(residual)))
    if profile['trace_substeps']:
        info['impulse']=audit_impulse(commands,measured[:,1:,:],np.max(abs(residual),axis=0))
    return info


def inspect(run,plan):
    m=verify(run)
    require(m['complete'] and m['accepted'] and m['inputs']['cases']['.']['sha256']==digest(plan),
            'wrong trial set')
    data=run/'work/trials'
    files=json.loads((data/'receipt.json').read_text())['files']
    spec=json.loads(plan.read_text())
    require(len(spec)==len(files)==28 and set(files)=={c['name']+'.npz' for c in spec}, 'expected 28 cases')
    results={}
    for c in spec:
        name=c['name']
        p=data/'results'/(name+'.npz')
        require(digest(p)==files[p.name],'collection hash')
        with np.load(p) as z:
            require(str(z['plan_hash'])==digest(plan) and json.loads(str(z['case']))==dict(c,boot=True),
                    'wrong trial')
            results[name]=evaluate(z,c)
            if name.endswith('-trace'):
                with np.load(p.with_name(name[:-6]+'.npz')) as twin:
                    results[name]['unhooked_match']={k:np.array_equal(z[k],twin[k])
                        for k in ('write','rows','arm_measured','fault')}
    return results


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("plan",type=Path)
    a=cli.parse_args()
    result=inspect(a.run,a.plan)
    write_json(a.run.parent/(a.run.name+"-impulses.json"),result)
    print('cases',len(result),'impulse checks',sum('impulse' in r for r in result.values()),
          'passing',sum(r.get('impulse',{}).get('passed',False) for r in result.values()))
