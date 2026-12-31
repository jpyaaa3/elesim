"""Audit pure pivot reversals from the physical 100 Hz traces, read-only.

A counterfactual is a one-actor-step replay on logged inputs. The change of
realized yaw must always be computed from a separate physics trajectory.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

if __package__:
    from .go2_compound_score import history, solver_audit, velocity, final_hold, stable
    from .go2_compound_transitions import segment, LEG_ORDER
else:
    from go2_compound_score import history, solver_audit, velocity, final_hold, stable
    from go2_compound_transitions import segment, LEG_ORDER


def reversal(case):
    k, command = case['switch'][0]
    n = case['n']
    key = case['key']
    sign = 1 if key=='Q' else -1
    if (key not in ('Q','E') or len(case['switch'])!=1 or k<50 or n-k!=200 or
            not np.array_equal(case.get('cmd',[0.,0.,.8*sign]),[0.,0.,.8*sign]) or
            not np.array_equal(command,[0.,0.,-.8*sign])):
        raise ValueError('Expected two pure, opposite 0.8 rad/s turns and 2 s after reversal')
    return k,n,-sign


def corrections(data,k,n,case):
    """Validate the logged proposal, aggregate command and 20 ms cadence."""
    if case['path']=='D0':
        return np.zeros((0,12))
    stride,log = data['stride_trace'],data['response_log']
    ticks = 2*np.arange(len(stride))
    if (stride.shape!=(len(ticks),21) or log.shape!=(len(ticks),28) or
            not np.isfinite(stride).all() or not np.isfinite(log).all() or
            not np.array_equal(stride[:,0],ticks) or len(ticks)*2<n):
        raise ValueError('Invalid joint observation times')
    delta = stride[:,1:13]
    prior = np.vstack([np.zeros((1,12)),delta[:-1]])
    limited = prior+np.clip(np.clip(log[:,4:16],-.04,.04)-prior,-.01,.01)
    if (not np.allclose(delta,limited,atol=1.e-12,rtol=0.) or
            not np.array_equal(delta,log[:,16:28]) or np.any(delta[ticks<k])):
        raise ValueError('Joint limiter or pre-reversal command changed')
    return delta


def audit(path):
    with np.load(path,allow_pickle=False) as a:
        case = json.loads(str(a['case']))
        k,n,sign = reversal(case)
        r,w,tr = a['rows'],a['write'],a['trace']
        fault = str(a['fault'])
        history(a,case,r,w,a['ms'],fault)
        if path.stem!=case['name'] or len(w)<n:
            raise ValueError(f'{path.name} is mislabeled or incomplete')
        one,_,solo,boot = solver_audit(a,case,w)
        delta = corrections(a,k,n,case)
        infer_ms = a['timing'][k+k%2:n:2,0]
        control_ms = a['elapsed_ms'][k:n]
        if (len(infer_ms)!=100 or len(control_ms)!=200 or not np.isfinite(infer_ms).all()
                or not np.isfinite(control_ms).all() or (infer_ms<=0).any() or (control_ms<=0).any()):
            raise ValueError('Missing post-reversal timing')
    if (tr.shape!=(len(w),39) or not np.isfinite(tr).all() or
            not np.array_equal(tr[:n,:3],r[:n,56:59]) or w[:n,1].any() or
            not np.allclose(tr[:n,15:27][:,LEG_ORDER],w[:n,7:19],atol=1.e-6,rtol=1.e-6)):
        raise ValueError('Command or motor-write mismatch')
    v = velocity(r)
    parts = [segment({},i,a,b,r[a,56:59],v,r)
             for i,(a,b) in enumerate(((0,k),(k,n)))]
    roll,pitch = abs(r[:,4:6]).max(0)
    ready = r[n+1:,9]>0
    home = final_hold(ready,100)
    stand = stable(ready,50)
    departed = np.flatnonzero(~ready)
    physical = (not fault and len(w)==n+220 and max(roll,pitch)<=10 and
                not r[:,7:9].any() and home and stand and one)
    rate = v[k:n,2]*sign
    crossed = np.flatnonzero(rate>0)
    active = np.flatnonzero(np.any(delta,axis=1))
    loads = r[n-50:n,10:14]
    pair = loads[:,[0,1]]+loads[:,[3,2]]
    dominant = pair>.70*pair.sum(1,keepdims=True)
    return dict(name=path.stem,turn_tick=k,stop_tick=n,
                before_pct=parts[0]['ratio_w_pct'],after_pct=parts[1]['ratio_w_pct'],
                windows_rad_s=rate.reshape(4,50).mean(1).tolist(),
                first_signed_interval_ms=int(10*crossed[0]) if len(crossed) else None,
                signed_angle_rad=.01*rate.sum(),loaded_last50=(loads>5).sum(0).tolist(),
                dominant_diagonal_last50=dominant.sum(0).tolist(),
                infer_ms_p50_p95=np.percentile(infer_ms,[50,95]).tolist(),
                control_ms_p50_p95_max=np.percentile(control_ms,[50,95,100]).tolist(),
                saturation_count=int((abs(tr[:n,3:15]-tr[:n,15:27])>1.e-6).sum()),
                first_delta_tick=int(2*active[0]) if len(active) else None,
                max_delta_rad=abs(delta).max(initial=0.),
                max_step_rad=abs(np.diff(delta,axis=0,prepend=np.zeros((1,12)))).max(initial=0.),
                stand_ticks=int(len(ready)-(departed[-1]+1 if len(departed) else 0)),
                roll_deg=roll,pitch_deg=pitch,stand100=home,stable50=stand,
                physical=bool(physical),boot=boot,solo=solo,
                combined=bool(physical and all(p['tracking'] for p in parts) and boot))


def first_difference(a,b):
    changed = np.flatnonzero(np.any(a!=b,axis=1))
    return int(changed[0]) if len(changed) else None


def compare(base,path):
    """Find the first write and next state that can be attributed to a branch."""
    with np.load(base,allow_pickle=False) as a, np.load(path,allow_pickle=False) as b:
        if not np.array_equal(a['rows'][:,56:59],b['rows'][:,56:59]) or not np.array_equal(a['mu'],b['mu']):
            raise ValueError('Different schedules or friction')
        act = first_difference(a['write'],b['write'])
        state = first_difference(a['rows'],b['rows'])
        return dict(first_write=act,first_state=state,max_first_step_nm=(
            float(abs(a['write'][act,7:19]-b['write'][act,7:19]).max())
            if act is not None and not (a['write'][act,1] or b['write'][act,1]) else None))


def probe(base,path):
    """Replay both reflection choices from the *same* measured D2 state."""
    from types import SimpleNamespace
    import torch
    from scipy.spatial.transform import Rotation
    from elesim_sim.robot.go2.home_gait.controller import ROOT
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.equations import JOINT_ORDER

    torch.set_num_threads(1)
    actor = torch.jit.load(str(ROOT/'diagonal_cts.pt'),map_location='cpu').eval()
    with np.load(path,allow_pickle=False) as a:
        case = json.loads(str(a['case']))
        k,n,sign = reversal(case)
        rows,tr = a['rows'],a['trace']
        delta = corrections(a,k,n,case)
    with np.load(base,allow_pickle=False) as a:
        same = np.array_equal(a['rows'][:k+1],rows[:k+1])
        reference = a['trace']
    if not case.get('reflect_current') or delta.any():
        raise ValueError('Use the frozen reflected D2 trajectory for replay')
    t = k+k%2
    def infer(reflected):
        gait = SimpleNamespace(frames=np.zeros((1,5,45),np.float32),diagonal_actor=actor)
        for idx in range(t-8,t+1,2):
            state = rows[idx:idx+1]
            gait.action = tr[idx-1:idx,27:39].copy()
            s = SimpleNamespace(omega=state[:,17:20],q=state[:,20:32],dq=state[:,32:44],
                                rot=Rotation.from_euler('xyz',np.deg2rad(state[:,4:7])).inv())
            predict(gait,s,tr[idx:idx+1,:3],reflected)
        return gait.action[0,JOINT_ORDER]
    current,anchor = infer(sign<0),infer(sign>0)
    error = .25*abs(current-tr[t,27:39][JOINT_ORDER]).max()
    alternate = .25*abs(anchor-reference[t,27:39][JOINT_ORDER]).max() if same else None
    return dict(actor_tick=t,observed_error_rad=error,reference_same_state=same,
                alternate_error_D0_rad=alternate,
                parity_delta_rad=float(.25*abs(current-anchor).max()))


def inspect(root,parent,actor=False):
    for prefix in ('','N-'):
        for pair in ('4-Q','5-E'):
            name = prefix+'flip'+pair
            d0,d2 = [root/'results'/(name[:-1]+p+'-'+name[-1]+'.npz') for p in ('D0','D2')]
            if not d0.exists():
                d0 = parent/'results'/d0.name
            yield audit(d0)
            yield dict(audit(d2),**compare(d0,d2),**(probe(d0,d2) if actor else {}))
            for mode in ('history','rate'):
                path = root/'followup/results'/(name+'-'+mode+'.npz')
                if path.exists():
                    yield dict(audit(path),**compare(d2,path))
    for path in sorted((root/'followup/results').glob('N-fresh-*-?-*.npz')):
        if path.stem.split('-')[-2] in ('Q','E'):
            yield audit(path)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('parent',type=Path)
    parser.add_argument('--probe',action='store_true')
    opts = parser.parse_args()
    for record in inspect(opts.root,opts.parent,opts.probe):
        print(json.dumps(record,allow_nan=False))
