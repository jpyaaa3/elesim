"""Matched PPO comparison for cross-track error at mirrored stride boundaries."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, PERIOD, feasible, tables
from go2_half_stride_heading import update_mean
from go2_knee_centered_ppo import SEED, STD, UPDATES
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import DRIFT, NET, passes_gait
from go2_knee_yaw_center import CENTER_DEG, MAX_CENTER, measure_centered
from go2_knee_yaw_damping import save_gait
from go2_knee_yaw_long import CYCLES
from go2_loop_gait_metrics import MAX_CYCLE_NET_DEG, MAX_BOUNDARY_DRIFT_DEG

CORRIDOR = .10
STEP_SCALE = .003


def boundary_error(trial):
    xy = trial.history[::PERIOD, :, :2] - trial.history[:1, :, :2]
    side = xy[:, :, 1]*np.cos(trial.h) - xy[:, :, 0]*np.sin(trial.h)
    return side.reshape(CYCLES+1, -1, 4)


def path_cost(trial, rows):
    side = boundary_error(trial)
    alive = np.arange(1, CYCLES+1)[:, None, None] <= rows[..., 0]
    excursion = np.where(alive, abs(side[1:])/CORRIDOR, 0.)
    step = np.where(alive, np.log1p(abs(np.diff(side, axis=0))/STEP_SCALE), 0.)
    cost = (step + excursion).sum(0)/np.maximum(rows[..., 0], 1) + excursion.max(0)
    return .5*(cost.mean(1)+cost.max(1))


def lane_ratios(rows, side):
    return np.maximum.reduce((rows[..., NET]/MAX_CYCLE_NET_DEG, rows[..., DRIFT]/MAX_BOUNDARY_DRIFT_DEG,
                              rows[..., MAX_CENTER]/CENTER_DEG, abs(side).max(0)/CORRIDOR))


def ranks(rows, side):
    ratio = lane_ratios(rows, side).max(1)
    gait = passes_gait(rows, CYCLES).sum(1)
    return np.lexsort((abs(side[-1]).max(1), ratio, -gait))


def report(path, rows, side):
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('table','source','idle_tick','cycles','first_side_m','mean_abs_step_m','peak_side_m',
                         'peak_cycle','final_side_m','first_net_deg','max_net_deg','max_drift_deg','max_center_deg',
                         'last5_center_deg','backward_m','knee_m','contacts','ratio','passes_gait'))
        ratio = lane_ratios(rows, side)
        for i, group in enumerate(rows):
            for lane, r in enumerate(group):
                e = side[:int(r[0])+1, i, lane]
                writer.writerow((i, 1+lane//2, (78,84)[lane%2], int(r[0]), e[1], abs(np.diff(e)).mean(),
                                 abs(e).max(), int(abs(e).argmax()), e[-1], r[22],r[NET],r[DRIFT],r[MAX_CENTER],
                                 r[8], -14.4*r[1], min(r[12:16]), r[4], ratio[i,lane], passes_gait(r,CYCLES)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source','prior','out'):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    with np.load(a.source) as data:
        source = dict(data)
    with np.load(a.prior/'train-seeds.npz') as data:
        # Frozen training anchors from the previous run, chosen before its selection.
        anchors = json.loads((a.prior/'decision.json').read_text())['seed_anchor_indices']
        starts = data['coeff'][anchors]
        kp, kd = (np.repeat(data[k][anchors], BATCH//2) for k in ('kp','kd'))
    variants = ('center','path')
    params = {v:[torch.nn.Parameter(torch.zeros(30)) for _ in starts] for v in variants}
    opts = {v:[torch.optim.Adam([m],lr=.10) for m in params[v]] for v in variants}
    rng = torch.Generator().manual_seed(SEED)
    trial = build_knee_trial(source, standing_entries(source,'select'), BATCH)
    entries = check_standing_entries(trial)
    (a.out/'settings.json').write_text(json.dumps(dict(seed=SEED,updates=UPDATES,anchors=anchors,
        source=str(a.source),prior=str(a.prior),entries=entries,step_scale_m=STEP_SCALE,corridor_m=CORRIDOR),indent=2))
    with np.load(a.prior/'selection.npz') as old:
        rows,_,_,_ = measure_centered(trial,old['coeff'],old['kp'],old['kd'],CYCLES)
        np.testing.assert_allclose(rows,old['rows'],rtol=0,atol=1e-6)
    side = boundary_error(trial)
    np.testing.assert_allclose(side[-1],rows[...,11],atol=1e-6)
    report(a.out/'rescore.csv',rows,side)
    np.savez(a.out/'rescore.npz',rows=rows,side=side)
    print('rescore verified; best minimax',ranks(rows,side)[0],flush=True)
    archive = {v:[] for v in variants}
    radii = (.85,1.3)
    for u in range(UPDATES):
        ticks = (65,70) if u%2==0 else (73,88)
        trial.replay_entries(source,[(lane,t-int(source['warmup'])) for lane in (0,1) for t in ticks])
        check_standing_entries(trial)
        noises = [torch.randn((BATCH//4,30),generator=rng) for _ in starts]
        for v in variants:
            old = [m.detach().clone() for m in params[v]]
            z = [m+torch.cat((n,-n)) for m,n in zip(old,noises)]
            coeff = np.concatenate([feasible(s+radius*STD*draw.numpy().reshape(-1,5,6))
                                    for s,radius,draw in zip(starts,radii,z)])
            rows,rewards,_,_ = measure_centered(trial,coeff,kp,kd,CYCLES,extra_cost=path_cost if v=='path' else 0.)
            side = boundary_error(trial)
            archive[v].append((coeff,rows,side))
            np.savez(a.out/f'{v}-{u+1}.npz',coeff=coeff,rows=rows,side=side,rewards=rewards)
            for j,(m,opt) in enumerate(zip(params[v],opts[v])):
                update_mean(m,opt,z[j],old[j],torch.as_tensor(np.split(rewards,2)[j],dtype=torch.float32))
            print(v,u+1,'best train ratio',round(lane_ratios(rows,side).max(1)[ranks(rows,side)[0]],2),flush=True)
    trial.replay_entries(source,standing_entries(source,'select'))
    winners = []
    decisions = {}
    for v in variants:
        coeff = np.concatenate([x[0] for x in archive[v]])
        rows = np.concatenate([x[1] for x in archive[v]])
        side = np.concatenate([x[2] for x in archive[v]],axis=1)
        keep = ranks(rows,side)[:BATCH]
        coeff = coeff[keep]
        gains = [g[keep%BATCH] for g in (kp,kd)]
        rows,_,_,_ = measure_centered(trial,coeff,*gains,CYCLES)
        side = boundary_error(trial)
        i = int(ranks(rows,side)[0])
        winners.append((coeff[i],gains[0][i],gains[1][i],rows[i],side[:,i]))
        report(a.out/f'{v}-selection.csv',rows,side)
        np.savez(a.out/f'{v}-selection.npz',coeff=coeff,kp=gains[0],kd=gains[1],rows=rows,side=side,keep=keep)
        eligible = passes_gait(rows,CYCLES).all(1) & (lane_ratios(rows,side).max(1)<=1)
        decisions[v]=dict(index=i,sample=int(keep[i]),eligible=int(eligible.sum()),holdout=None)
    c,p,d = (np.tile(np.stack(values), (BATCH//2,)+(1,)*np.ndim(values[0])) for values in zip(*(w[:3] for w in winners)))
    rows,_,_,_ = measure_centered(trial,c,p,d,CYCLES,record=True,record_lanes=8)
    side=boundary_error(trial)
    for i,v in enumerate(variants):
        np.testing.assert_allclose(rows[i],winners[i][3],atol=1e-6,rtol=0)
        np.testing.assert_allclose(side[:,i],winners[i][4],atol=1e-6,rtol=0)
        sl=slice(4*i,4*i+4)
        streams={k:np.asarray(x)[:,sl] for k,x in trial.recording.items()}
        np.savez_compressed(a.out/f'{v}-trace.npz',state=trial.history[:,sl],heading=trial.h[sl],
            entries=trial.entries,idle_ticks=[e['idle_tick'] for e in entries],links=[link.name for link in trial.plant.robot.links],
            half_goal_rad=tables(c[i:i+1])[0,:PERIOD//2],**streams)
    if any(v['eligible'] for v in decisions.values()):
        trial.replay_entries(source,standing_entries(source,'knee_holdout'))
        rows,_,_,_=measure_centered(trial,c,p,d,CYCLES)
        side=boundary_error(trial)
        np.savez(a.out/'holdout.npz',rows=rows[:2],side=side[:,:2])
        for i,v in enumerate(variants):
            if decisions[v]['eligible']:
                passed=bool(passes_gait(rows[i],CYCLES).all() and lane_ratios(rows,side)[i].max()<=1)
                decisions[v]['holdout']=passed
                if passed:
                    save_gait(a.out/f'{v}-selected.npz',c[i],p[i],d[i])
    (a.out/'decision.json').write_text(json.dumps(decisions,indent=2))
    print(decisions,flush=True)


if __name__=='__main__':
    main()
