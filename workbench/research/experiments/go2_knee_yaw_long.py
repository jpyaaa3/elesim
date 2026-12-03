"""Continue the strict mirrored Home gait on 30-cycle training and selection windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, PERIOD, feasible, tables
from go2_half_stride_clearance import MIN_SPEED
from go2_half_stride_heading import update_mean
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import DRIFT, NET, TRACKING_FIELDS, measure, passes_gait, passes_tracking, rank
from go2_knee_yaw_damping import TRAIN_FAMILIES, TRAIN_PACE, read_gait, save_gait
from go2_loop_gait_metrics import MAX_BOUNDARY_DRIFT_DEG, MAX_CYCLE_NET_DEG, cycle_yaw

CYCLES = 30
SEED = 20261210
STD = np.array([[.0025,.006,.006,.0025,.006,.006],
                [.003,.007,.007,.003,.007,.007], [.003,.007,.007,.003,.007,.007],
                [.0015,.003,.003,.0015,.003,.003], [.0015,.003,.003,.0015,.003,.003]])


def distinct_leaders(coeff, kp, kd, rows, cycles, pace, count, exclude=()):
    """Reserve slots for low single-cycle turns, low drift and the combined ranking."""
    physical = passes_gait(rows, cycles, pace).all(axis=1)
    net, drift = rows[:, :, NET].max(axis=1), rows[:, :, DRIFT].max(axis=1)
    orders = [sorted(range(len(rows)), key=lambda i:rank(rows[i],cycles)),
              np.lexsort((drift,net,~physical)), np.lexsort((net,drift,~physical))]
    chosen = []
    seen = {(c.tobytes(),float(p),float(d)) for c,p,d in exclude}
    for group in zip(*orders):
        for i in group:
            key = (coeff[i].tobytes(),float(kp[i]),float(kd[i]))
            if key not in seen:
                chosen.append(int(i))
                seen.add(key)
                if len(chosen)==count:
                    return chosen
    raise ValueError('Not enough distinct full gait tables for the requested batch')


def read_training_tables(directory):
    settings=json.loads((directory/'settings.json').read_text())
    if tuple(settings['fields']) != TRACKING_FIELDS:
        raise ValueError('Expected strict-yaw tracking row schema')
    blocks=[]
    names=[]
    for labels in TRAIN_FAMILIES.values():
        for label in labels:
            with np.load(directory/f'{label}.npz') as data:
                blocks.append(tuple(data[key] for key in ('coeff','kp','kd','rows')))
                names.extend((label,i) for i in range(len(data['rows'])))
    return tuple(np.concatenate(arrays) for arrays in zip(*blocks)), names


def evaluate_finalists(trial,source,finalists,reference,out,*,reference_index):
    coeff,kp,kd=(np.stack(v) for v in zip(*finalists))
    trial.replay_entries(source,standing_entries(source,'select'))
    (out/'select-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))
    rows,_=measure(trial,coeff,kp,kd,CYCLES)
    eligible=passes_tracking(rows,CYCLES).all(axis=1)
    physical=passes_gait(rows,CYCLES).all(axis=1)
    idx=min(range(BATCH),key=lambda i:rank(rows[i],CYCLES))
    _,net,_,_=cycle_yaw(trial.history,trial.h,period=PERIOD)
    np.savez(out/'selection.npz',coeff=coeff,kp=kp,kd=kd,rows=rows,idx=idx,eligible=eligible,
             physical=physical,cycle_net_deg=net.reshape(CYCLES,BATCH,4))
    decision=dict(best_index=idx,reference_index=reference_index,physical_count=int(physical.sum()),
                  selection_eligible_count=int(eligible.sum()),selection_passed=bool(eligible[idx]),
                  holdout_passed=None,accepted=False)
    decision_path=out/'decision.json'
    decision_path.write_text(json.dumps(decision,indent=2))
    print('selection',decision,flush=True)
    if not eligible[idx]:
        return
    winner=coeff[idx].copy(),float(kp[idx]),float(kd[idx])
    save_gait(out/'selection-candidate.npz',*winner)
    trial.replay_entries(source,standing_entries(source,'knee_holdout'))
    (out/'holdout-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))
    coeff[:],kp[:],kd[:]=winner
    coeff[0],kp[0],kd[0]=reference
    rows,_=measure(trial,coeff,kp,kd,CYCLES,record=True)
    np.savez(out/'holdout.npz',labels=['incumbent','candidate'],rows=rows[:2],entries=trial.entries)
    for j,label in enumerate(('incumbent','candidate')):
        lanes=slice(j*4,(j+1)*4)
        streams={key:np.asarray(value)[:,lanes] for key,value in trial.recording.items()}
        np.savez_compressed(out/f'holdout-{label}-trace.npz',state=trial.history[:,lanes],
                            heading=trial.h[lanes],entries=trial.entries,
                            links=[link.name for link in trial.plant.robot.links],
                            half_goal_rad=tables(coeff[j:j+1])[0,:PERIOD//2],**streams)
    accepted=bool(passes_tracking(rows[1],CYCLES).all())
    if accepted:
        save_gait(out/'selected.npz',*winner)
    decision.update(holdout_passed=accepted,accepted=accepted)
    decision_path.write_text(json.dumps(decision,indent=2))
    print('holdout',decision,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','reference','strict_run','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    with np.load(args.source) as data:
        source=dict(data)
    reference=read_gait(args.reference)
    train,names=read_training_tables(args.strict_run)
    parent_ids=distinct_leaders(*train,8,TRAIN_PACE,7,exclude=[reference])
    parents=[reference]+[(train[0][i],train[1][i],train[2][i]) for i in parent_ids]
    settings=dict(seed=SEED,cycles=CYCLES,updates=3,fields=TRACKING_FIELDS,
                  max_cycle_net_deg=MAX_CYCLE_NET_DEG,max_boundary_drift_deg=MAX_BOUNDARY_DRIFT_DEG,
                  source=str(args.source),reference=str(args.reference),train_archives=str(args.strict_run),
                  parents=['incumbent']+[names[i] for i in parent_ids],gaussian_std_rad=STD.tolist())
    with (out/'settings.json').open('x') as f:
        json.dump(settings,f,indent=2)
    rng=torch.Generator().manual_seed(SEED)
    mean=torch.nn.Parameter(torch.zeros(30))
    optimizer=torch.optim.Adam([mean],lr=.13)
    trial=build_knee_trial(source,standing_entries(source,'train'),BATCH)
    (out/'train-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))

    archive=[]
    def sample(label,coeff,kp,kd):
        rows,rewards=measure(trial,coeff,kp,kd,CYCLES)
        _,net,_,_=cycle_yaw(trial.history,trial.h,period=PERIOD)
        np.savez(out/f'{label}.npz',coeff=coeff,kp=kp,kd=kd,rows=rows,rewards=rewards,
                 cycle_net_deg=net.reshape(CYCLES,len(coeff),4))
        archive.append((coeff.copy(),kp.copy(),kd.copy(),rows))
        idx=min(range(len(rows)),key=lambda i:rank(rows[i],CYCLES))
        r=rows[idx]
        print(label,'best',idx,'max net',r[:,NET].max(),'max drift',r[:,DRIFT].max(),
              'slowest',-r[:,1].max(),'min knee',r[:,12:16].min(),flush=True)
        return idx,rewards

    # First eight are unmodified. The remaining 24 explore the same parents locally.
    coeff=np.stack([p[0] for p in parents]*(BATCH//len(parents)))
    kp=np.tile([p[1] for p in parents],BATCH//len(parents))
    kd=np.tile([p[2] for p in parents],BATCH//len(parents))
    perturb=torch.randn((BATCH-len(parents),5,6),generator=rng).numpy()
    coeff[len(parents):]=feasible(coeff[len(parents):]+STD*perturb)
    i,_=sample('train30-seeds',coeff,kp,kd)
    anchor,k,d=coeff[i].copy(),float(kp[i]),float(kd[i])
    kp,kd=np.full(BATCH,k),np.full(BATCH,d)
    for u in range(1,4):
        old=mean.detach().clone()
        noise=torch.randn((BATCH//2,30),generator=rng)
        z=old+torch.cat((noise,-noise))
        coeff=feasible(anchor+STD*z.numpy().reshape(BATCH,5,6))
        _,rewards=sample(f'train30-ppo-{u}',coeff,kp,kd)
        update_mean(mean,optimizer,z,old,torch.as_tensor(rewards,dtype=torch.float32))

    ca,pa,da,ra=(np.concatenate(arrays) for arrays in zip(*archive))
    center=feasible(anchor+STD*mean.detach().numpy().reshape(1,5,6))[0]
    fixed=[(center,k,d),reference]
    if not (np.array_equal(anchor,reference[0]) and (k,d)==reference[1:]):
        fixed.append((anchor,k,d))
    ids=distinct_leaders(ca,pa,da,ra,CYCLES,MIN_SPEED,BATCH-len(fixed),exclude=fixed)
    finalists=fixed+[(ca[i],pa[i],da[i]) for i in ids]
    evaluate_finalists(trial,source,finalists,reference,out,reference_index=1)


if __name__=='__main__':
    main()
