"""Fit forward foot placement while preserving the frozen #28 tracking controller."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def candidates(parent, refine, pace, coupled):
    from go2_cts_half_stride_ppo import mirror, limits
    from go2_stop28 import foot_offsets, leg_angles

    half=np.array(parent['final_half_rad'])
    feet=foot_offsets(np.concatenate([half,mirror(half)]).reshape(24,4,3))
    phase=np.arange(24)
    # Balance the hind sole against its diagonal forefoot as the latter descends.
    fore=feet[:,[1,0],2]
    stance=np.clip((np.quantile(fore,.8,axis=0)-fore)/np.maximum(np.ptp(fore,axis=0),.001),0,1)
    rng=np.random.default_rng(28)
    rows=[parent]
    lo,hi=limits()
    if coupled:
        from scipy.stats import qmc
        samples=qmc.scale(qmc.Sobol(5,scramble=True,seed=28).random_base2(5),
                          [-1.5,-.008,-.012,-.012,.99],[1.5,.008,.012,.012,1.09])
    elif pace:
        # Recover lost travel per cycle while retaining the selected touchdown pattern.
        samples=[(stride,balance) for stride in np.linspace(1.025,1.115,10) for balance in (-.012,0.,.012)]
    elif refine:
        # Shift the whole load transfer against the fixed yaw waveform. Vary
        # the forefoot lever arm only around its loaded half of the cycle.
        samples=rng.uniform([-.85,-.004,-.006,-.003],[.85,.004,.006,.003],(32,4))
    else:
        samples=rng.uniform([-1.5,-.006,.97,-.004],[1.5,.010,1.04,.006],(24,4))
    for parameters in samples:
        f=feet.copy()
        if coupled:
            # Move the touchdown vertically in phase without delaying the propulsive stroke.
            delay,depth,fore_x,hind_x,stride=parameters
            t=(phase+delay)%24
            i=t.astype(int)
            u=(t-i)[:,None]
            f[:,2:,2]=(1-u)*feet[i,2:,2]+u*feet[(i+1)%24,2:,2]-depth*stance
            centre=feet[:,:,0].mean(0)
            f[:,:,0]=centre+stride*(feet[:,:,0]-centre)
            f[:,:2,0]+=fore_x
            f[:,2:,0]+=hind_x
        elif pace:
            stride,balance=parameters
            scale=np.repeat([stride+balance,stride-balance],2)
            centre=feet[:,:,0].mean(0)
            f[:,:,0]=centre+scale*(feet[:,:,0]-centre)
        else:
            shift,depth,fore_aft,width=parameters
            t=(phase+shift)%24
            i=t.astype(int)
            u=(t-i)[:,None,None]
            shifted=(1-u)*feet[i]+u*feet[(i+1)%24]
            if refine:
                f=shifted
                f[:,:2,2]+=depth*stance[:,::-1]
                f[:,:2,0]+=fore_aft*stance[:,::-1]
                f[:,:2,1]+=width*np.array([1,-1])*stance[:,::-1]
            else:
                f[:,2:]=shifted[:,2:]
                f[:,2:,2]-=depth*stance
                f[:,:,0]=feet[:,:,0].mean(0)+fore_aft*(f[:,:,0]-feet[:,:,0].mean(0))
                f[:,2:,1]+=width*np.array([1,-1])*stance
        q=leg_angles(f).reshape(24,12)
        table=np.clip(q[:12],lo,hi)
        if np.any((mirror(table)<lo)|(mirror(table)>hi)):
            continue
        rows.append(dict(parent,final_half_rad=table.tolist()))
    return rows


def rank(paths, reference_load, pace, coupled):
    groups={}
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                groups.setdefault(int(row['candidate']),[]).append(row)
    if not groups or any(len(rows)!=4*len(paths) for rows in groups.values()):
        raise ValueError('Ranking requires all four starts per candidate and training bank')
    def score(item):
        _,rows=item
        v=lambda k:np.array([float(r[k]) for r in rows])
        fail=(v('path28_cycles')<30)|(v('path28_path')>.1)|(v('path28_knee')<.15)|(v('path28_hits')>0)
        step=v('path28_step')
        cost=step.max()+step.mean()+15*abs(v('cruise_m_s')-.8).max()+2*np.maximum(v('path28_center')-.5,0).max()
        cost+=3*np.abs(v('cycles_2_4_paired_load')-reference_load).mean()
        pace_error=abs(np.median(v('cruise_m_s'))-.8)
        if coupled:
            # Compare all three objectives on training starts before reopening the 20 cases.
            load_shortfall=max(0.,.56-np.median(v('cycles_2_4_paired_load')))
            return (fail.sum(),max(0.,pace_error-.005)+load_shortfall,
                    -((step<=.25)&~fail).sum(),cost)
        return fail.sum(),(max(0,pace_error-.005) if pace else 0),-((step<=.25)&~fail).sum(),cost
    return sorted(groups.items(),key=score)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    stages=parser.add_mutually_exclusive_group()
    stages.add_argument('--coupled',action='store_true')
    stages.add_argument('--pace',action='store_true')
    stages.add_argument('--refine',action='store_true')
    parser.add_argument('--scores',nargs='+',type=Path)
    parser.add_argument('--teacher',type=Path)
    args=parser.parse_args()
    source=json.loads(args.parent.read_text())
    if args.scores:
        if not args.teacher:
            parser.error('--scores requires --teacher')
        from go2_forward_mirror import diagonal_load_fraction
        with np.load(args.teacher) as trace:
            reference_load=diagonal_load_fraction(trace['foot_loads_n'][48:192]).mean()
        order=rank(args.scores,reference_load,args.pace,args.coupled)
        print('ranked candidate indices:',[i for i,_ in order])
        policy=source[order[0][0]]
    else:
        policy=candidates(source,args.refine,args.pace,args.coupled)
    args.output.write_text(json.dumps(policy,indent=2))
