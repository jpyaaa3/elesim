"""Reproduce command probes, offline reward controls, and single/batch parity.

Run with the installed development wrapper:
python3 -m workbench.research.analysis.go2_compound_diagnostic ROOT

The input consists of existing simulation trials; no simulator, optimizer
or stochastic policy is run. Only the frozen CTS and its zero residual are
evaluated on shared histories. Counterfactual rows are not physical trials.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .go2_compound_score import velocity, final_hold
from ..experiments.go2_compound_batch import identical_inputs
from ..experiments.go2_compound_residual import CTS_SHA256, _stance_drift
from ..experiments.go2_compound_reward import tracking_reward, terminal_reward
from ..experiments.go2_compound_trial import ORDER, command

DEFAULT_CTS = (Path(__file__).resolve().parents[3] /
               'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/diagonal_cts.pt')
START, END = 150,198
MOTION = 350
FOOT = ('FL','FR','RL','RR')


def load(src,name,key,n,*,batch=False):
    path = src/(name+'.npz')
    with np.load(path,allow_pickle=False) as a:
        fields = ('rows','trace','arm0','fault','case','scale','mu')
        d = {k:a[k] for k in fields if k in a}
    r = d['rows']
    if (r.shape!=(n+221,59) or not np.isfinite(r).all() or
            not np.array_equal(r[:,0],np.arange(n+221)) or str(d['fault']) or
            not np.allclose(r[:n,56:59],command(key),rtol=0,atol=1e-8) or r[n:,56:59].any()):
        raise ValueError(f'Expected a complete nominal trajectory: {name}')
    if batch:
        if d['scale']!=1.:
            raise ValueError(f'Expected nominal batch: {name}')
    else:
        case = json.loads(str(d['case']))
        if (case['name']!=name or case['key']!=key or case['path']!='B' or
                case.get('n',350)!=n or case.get('mu',1.)!=1.):
            raise ValueError(f'Wrong trial: {name}')
    if 'trace' in d and (d['trace'].shape!=(n+220,39) or not np.isfinite(d['trace']).all()):
        raise ValueError(f'Invalid command trace: {name}')
    return d


def effects(src):
    """Hold the external denominator fixed. The internal pulse lasts 48 ticks."""
    detail, comparisons = [],[]
    for key in ('WQ','SE','AQ','DQ'):
        u = command(key)
        lin = int(u[1]!=0)
        for axis in ([lin,2] if key=='WQ' else [lin]):
            tags = ('zero','repeat','minus','plus') if axis!=2 else ('zero','repeat','yaw-1','yaw1')
            ratios = []
            for tag,sign in zip(tags,(0,0,-1,1)):
                name = f'effect-{tag}-B-{key}'
                d = load(src,name,key,200)
                r,tr = d['rows'],d['trace']
                delta = .1*sign*u[axis]
                expected = np.tile(u,(200,1))
                expected[START:END,axis]+=delta
                np.testing.assert_allclose(tr[:200,:3],expected,rtol=0,atol=1e-8,err_msg=name)
                if tag=='zero':
                    ref = d
                np.testing.assert_array_equal(r[:START+1],ref['rows'][:START+1],err_msg=name)
                for item in ('arm0','mu'):
                    np.testing.assert_array_equal(d[item],ref[item],err_msg=name)
                np.testing.assert_array_equal(tr[:START],ref['trace'][:START],err_msg=name)
                v = velocity(r)[START:END].mean(0)
                ratios.append(float(v[axis]/u[axis]*100))
                contacts = r[START:END+1,10:14]>5
                new = np.argwhere(contacts[1:]&~contacts[:-1])
                clipped = abs(tr[START:END,3:15]-tr[START:END,15:27])>1e-6
                detail.append(dict(name=name,key=key,axis='xyw'[axis],kind='physics',tag=tag,
                                   delta=delta,vx=v[0],vy=v[1],wz=v[2],ratio_pct=ratios[-1],
                                   linear_pct=v[lin]/u[lin]*100,yaw_pct=v[2]/u[2]*100,
                                   tilt_deg=abs(r[START:END+1,4:6]).max(),
                                   saturation_pct=100*clipped.mean(),landings=len(new),
                                   contact_ticks='|'.join(f'{START+t+1}:{FOOT[i]}' for t,i in new)))
            zero,repeat,minus,plus = ratios
            noise = abs(zero-repeat)
            gain = abs(100-zero)-min(abs(100-minus),abs(100-plus))
            comparisons.append(dict(key=key,axis='xyw'[axis],zero_pct=zero,repeat_pct=repeat,
                                    minus_pct=minus,plus_pct=plus,repeat_error_pp=noise,
                                    best_gain_pp=gain,improved_above_repeat=gain>noise,
                                    both_sides_respond=minus<zero-noise and plus>zero+noise,
                                    reaches_band=any(90<=q<=110 for q in ratios)))
    return detail,comparisons


def controls(r):
    """Counterfactual edits keep command, tilt and terminal outcome unless noted."""
    yield 'recorded','physics',r,False
    reverse = r.copy()
    reverse[:,1:3] = 2*r[0,1:3]-r[:,1:3]
    yield 'reverse_xy','synthetic',reverse,False
    still = r.copy()
    still[:,[1,2,6]] = r[0,[1,2,6]]
    yield 'stationary','synthetic',still,False
    drag = r.copy()
    feet = drag[:,44:56].reshape(-1,4,3)
    contact = r[:,10:14]>5
    # Add 20 mm of sliding along +x after each touchdown. Keep touchdown fixed.
    sustained = np.vstack((np.zeros((1,4),bool),contact[1:]&contact[:-1]))
    feet[:,:,0] += .02*sustained
    yield 'slide_20mm','synthetic',drag,False
    yield 'fault_at_175','synthetic',r[:176],True


def reward(r,fault):
    """Score only the observed 50 Hz actions, including partial failure steps."""
    last = min(MOTION,len(r)-1)
    end = np.minimum(np.arange(2,last+2,2),last)
    start = np.maximum(0,end-20)
    accum = np.vstack((np.zeros(3),velocity(r[:last+1]).cumsum(0)))
    vel = (accum[end]-accum[start])/(end-start)[:,None]
    cmd = r[0,56:59]
    axis = int(cmd[1]!=0)
    first = np.arange(1,last+1,2)
    tilt = abs(r[:last+1,4:6]).max(1)
    slip = _stance_drift(r[:last+1])
    score = tracking_reward(vel[:,axis]/cmd[axis],vel[:,2]/cmd[2],
                            cross_mps=vel[:,1-axis],tilt_deg=np.maximum(tilt[first],tilt[end]),
                            stance_drift_m=np.maximum(slip[first],slip[end]),
                            residual_delta_fraction=0.)
    home = not fault and final_hold(r[MOTION+1:,9]>0,100)
    terminal = terminal_reward(home=home,fault=fault,remaining_motion_steps=MOTION//2-len(score))
    return dict(steps=len(score),motion_sum=float(score.sum()),terminal=terminal,
                total=float(score.sum()+terminal),home=home,fault=fault,
                max_stance_mm=1000*slip.max())


def rewards(rows):
    results = []
    for key,r in rows.items():
        for label,kind,edited,fault in controls(r):
            metrics = reward(edited,fault)
            if kind=='physics':
                reference = metrics['total']
            results.append(dict(key=key,kind=kind,variant=label,**metrics,
                                loss_vs_recorded=reference-metrics['total']))
    return results


def parity(src,refs,cts):
    if sha256(cts.read_bytes()).hexdigest()!=CTS_SHA256:
        raise ValueError('Frozen actor hash mismatch')
    states = np.stack([refs[k]['rows'][:MOTION] for k in ORDER],axis=1)
    model = torch.jit.load(str(cts),map_location='cpu').eval()
    errors = identical_inputs(model,states)
    table = []
    for key,err in zip(ORDER,errors):
        single = refs[key]
        batch = load(src,f'parity2/batch-0-{key}',key,MOTION,batch=True)
        a,b = single['rows'],batch['rows']
        distance = 1000*np.linalg.norm(a[:,1:4]-b[:,1:4],axis=1)
        u = command(key)
        axis = int(u[1]!=0)
        va,vb = (velocity(r)[150:MOTION].mean(0) for r in (a,b))
        table.append(dict(key=key,shared_inputs=MOTION//2,max_action_abs=err,
                          initial_row_max=abs(a[0]-b[0]).max(),
                          initial_arm_max=abs(single['arm0']-batch['arm0']).max(),
                          max_walk_mm=distance[:MOTION+1].max(),max_stop_mm=distance[MOTION:].max(),
                          linear_diff_pp=100*(vb[axis]-va[axis])/u[axis],
                          yaw_diff_pp=100*(vb[2]-va[2])/u[2],
                          tilt_single_deg=abs(a[:,4:6]).max(),tilt_batch_deg=abs(b[:,4:6]).max(),
                          home_single=final_hold(a[MOTION+1:,9]>0,100),
                          home_batch=final_hold(b[MOTION+1:,9]>0,100)))
    return table


def report(root,cts=DEFAULT_CTS):
    src,out = root/'results',root/'diagnostic'
    probes,responses = effects(src)
    refs = {k:load(src,f'ref-B-{k}',k,MOTION) for k in ORDER}
    controls_table = rewards({k:v['rows'] for k,v in refs.items()})
    parity_table = parity(src,refs,cts)
    out.mkdir(exist_ok=True)
    for label,rows in (('probes',probes),('responses',responses),('controls',controls_table),
                       ('parity',parity_table)):
        with (out/f'diagnostic_{label}.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    synthetic = [r for r in controls_table if r['kind']=='synthetic']
    report = dict(physical_probe_files=len({row['name'] for row in probes}),
                  physical_probe_window=[START,END],probe_axes=len(responses),
                  improved_above_repeat=sum(r['improved_above_repeat'] for r in responses),
                  reward_controls=len(synthetic),
                  controls_below_recorded=sum(r['loss_vs_recorded']>0 for r in synthetic),
                  cts_sha256=CTS_SHA256,shared_inputs=sum(r['shared_inputs'] for r in parity_table),
                  max_action_abs=float(max(r['max_action_abs'] for r in parity_table)),
                  max_initial_diff=float(max(max(r['initial_row_max'],r['initial_arm_max']) for r in parity_table)),
                  walk_mm=float(max(r['max_walk_mm'] for r in parity_table)),
                  stop_mm=float(max(r['max_stop_mm'] for r in parity_table)))
    text = json.dumps(report,indent=2,allow_nan=False)
    (out/'diagnostic_summary.json').write_text(text+'\n')
    print(text)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--cts',type=Path,default=DEFAULT_CTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report(args.root,args.cts)
