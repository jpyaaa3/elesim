"""Test launch phase and rear-leg timing on two fixed, force-limited mirrored gaits."""
import argparse
import json
from pathlib import Path

import numpy as np

from go2_cts_half_stride_ppo import BATCH, PERIOD, limits, tables
from go2_half_stride_clearance import MIN_SPEED
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import DRIFT, NET, TRACKING_FIELDS, measure, passes_gait, rank
from go2_knee_yaw_damping import read_gait
from go2_knee_yaw_long import CYCLES, distinct_leaders, evaluate_finalists
from go2_loop_gait_metrics import cycle_yaw


def select_parents(directory):
    if tuple(json.loads((directory/'settings.json').read_text())['fields']) != TRACKING_FIELDS:
        raise ValueError('Expected full-horizon tracking metrics')
    candidates=[]
    for name in ['train30-seeds']+[f'train30-ppo-{i}' for i in (1,2,3)]:
        with np.load(directory/f'{name}.npz') as data:
            for i,r in enumerate(data['rows']):
                if passes_gait(r,CYCLES).all():
                    candidates.append((r[:,NET].max(),r[:,DRIFT].max(),name,i,
                                       data['coeff'][i],float(data['kp'][i]),float(data['kd'][i])))
    if not candidates:
        raise ValueError('No physically qualified 30-cycle training parent')
    first=min(candidates,key=lambda item:item[:2])
    distinct=[c for c in candidates if not (np.array_equal(c[4],first[4]) and c[5:]==first[5:])]
    if not distinct:
        raise ValueError('Expected two distinct physically qualified training parents')
    return [first,min(distinct,key=lambda item:(item[1],item[0]))]


def shifted_tables(coeff, offsets):
    """Rotate each Fourier pair analytically. Offsets are in 20 ms ticks."""
    offsets=np.asarray(offsets,dtype=float)
    front=offsets[:,0]
    rear=front+offsets[:,1]
    t=np.repeat(np.column_stack((front,rear)),3,axis=1)*(2*np.pi/PERIOD)
    result=np.repeat(coeff[None],len(offsets),axis=0)
    for harmonic in (1,2):
        s,c=np.sin(harmonic*t),np.cos(harmonic*t)
        i,j=2*harmonic-1,2*harmonic
        result[:,i]=c*coeff[i]-s*coeff[j]
        result[:,j]=s*coeff[i]+c*coeff[j]
    result[(offsets==0).all(axis=1)]=coeff
    return result


def phase_grid(parent,center=None):
    if center is None:
        nominal=np.array([(a,b) for a in (0,-2,2,12) for b in (0,-1,1,2)])
        pool=nominal
    else:
        # Each axis may have a narrow legal interval for the fitted calf waveform.
        # Pick the nearest admissible pair to each target without shifting a joint mean.
        nominal=center+np.array([(a,b) for a in (0,-.5,.5,1) for b in (0,-.5,.5,1)])
        steps=np.arange(-64,65,4)/64.
        pool=center+np.stack(np.meshgrid(steps,steps),axis=-1).reshape(-1,2)
    coeff=shifted_tables(parent,pool)
    lo,hi=limits()
    goals=tables(coeff)
    legal=np.flatnonzero(((goals>=lo)&(goals<=hi)).all(axis=(1,2)))
    if not len(legal):
        raise ValueError('No admissible phase offsets')
    picked=[]
    for target in nominal:
        available=legal[~np.isin(legal,picked)]
        # Repeated controls are preferable to sending unvalidated goals to physics.
        if not len(available):
            available=legal
        idx=available[np.argmin(((pool[available]-target)**2).sum(1))]
        picked.append(idx)
    return coeff[picked],pool[picked]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','reference','long_train','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    with np.load(args.source) as d:
        source=dict(d)
    reference=read_gait(args.reference)
    parents=select_parents(args.long_train)
    settings=dict(source=str(args.source),reference=str(args.reference),long_train=str(args.long_train),
                  fields=TRACKING_FIELDS,cycles=CYCLES,
                  offsets_unit='20-ms control ticks; common and additional rear offset',
                  parents=[dict(checkpoint=p[2],index=p[3],train_max_net=p[0],train_max_drift=p[1]) for p in parents])
    with (out/'settings.json').open('x') as f:
        json.dump(settings,f,indent=2)
    trial=build_knee_trial(source,standing_entries(source,'train'),BATCH)
    (out/'train-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))

    archive=[]
    def sample(name,centers):
        groups=[phase_grid(p[4],c) for p,c in zip(parents,centers)]
        coeff,offsets=(np.concatenate(v) for v in zip(*groups))
        kp=np.repeat([p[5] for p in parents],BATCH//2)
        kd=np.repeat([p[6] for p in parents],BATCH//2)
        rows,rewards=measure(trial,coeff,kp,kd,CYCLES)
        _,net,_,_=cycle_yaw(trial.history,trial.h,period=PERIOD)
        np.savez(out/f'{name}.npz',coeff=coeff,kp=kp,kd=kd,rows=rows,rewards=rewards,
                 offsets=offsets,cycle_net_deg=net.reshape(CYCLES,BATCH,4))
        archive.append((coeff,kp,kd,rows))
        winners=[min(range(a,a+BATCH//2),key=lambda i:rank(rows[i],CYCLES)) for a in (0,BATCH//2)]
        print(name,[(i, offsets[i].tolist(), rows[i,:,NET].max(), rows[i,:,DRIFT].max()) for i in winners],flush=True)
        return rows,offsets[winners],winners

    rows,centers,winners=sample('train-phase',[None,None])
    if any(rank(rows[w],CYCLES)<rank(rows[j*BATCH//2],CYCLES) for j,w in enumerate(winners)):
        sample('train-phase-fine',centers)
    ca,pa,da,ra=(np.concatenate(v) for v in zip(*archive))
    fixed=[reference]+[(p[4],p[5],p[6]) for p in parents]
    ids=distinct_leaders(ca,pa,da,ra,CYCLES,MIN_SPEED,BATCH-len(fixed),exclude=fixed)
    finalists=fixed+[(ca[i],pa[i],da[i]) for i in ids]
    evaluate_finalists(trial,source,finalists,reference,out,reference_index=0)


if __name__=='__main__':
    main()
