"""Local PPO for the path-qualified #28. Match speed separately at each start."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, PERIOD, feasible, tables
from go2_half_stride_heading import update_mean
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import DRIFT, NET, passes_gait
from go2_knee_yaw_center import FIRST_NET, MAX_CENTER, measure_centered
from go2_knee_yaw_damping import save_gait
from go2_knee_yaw_long import CYCLES, STD
from go2_path_ab import CORRIDOR, boundary_error, lane_ratios, path_cost, report

ANGLES = [FIRST_NET, NET, DRIFT, MAX_CENTER]
RADII = (.04, .12, .3)


def scores(rows, side):
    """Row zero is the matched reference. Compare angle maxima across all four starts."""
    speed_deficit = np.maximum(0., rows[..., 1] - rows[0, :, 1]).max(1)
    peak = abs(side).max((0,2))
    gait = passes_gait(rows, CYCLES).all(1)
    keep = gait & (peak <= CORRIDOR) & (speed_deficit == 0)
    maxima = rows[..., ANGLES].max(1)
    relative = maxima / np.maximum(maxima[0], 1.e-8)
    ratio = lane_ratios(rows, side).max(1)
    passed = keep & (ratio <= 1.)
    loss = (np.log1p(relative).mean(1) + np.log1p(relative.max(1)) +
            .25*np.log1p(ratio) + 12*np.maximum(0., peak-CORRIDOR) + 100*speed_deficit)
    order = np.lexsort((loss, relative.max(1)>=1., ~keep, ~passed))
    return order, keep, passed, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source','prior','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    out=args.out
    with np.load(args.source) as d:
        source=dict(d)
    with np.load(args.prior/'path-selection.npz') as d:
        base=d['coeff'][28]
        kp,kd=(np.full(BATCH,d[k][28]) for k in ('kp','kd'))
        prior_rows,prior_side=d['rows'][28],d['side'][:,28]
    rng=torch.Generator().manual_seed(20261212)
    means=[torch.nn.Parameter(torch.zeros(30)) for _ in RADII]
    opts=[torch.optim.Adam([m],lr=.12) for m in means]
    (out/'settings.json').open('x').write(json.dumps(dict(source=str(args.source),prior=str(args.prior),
        index=28,seed=20261212,updates=6,radii=RADII,speed='at least matched reference in each lane',
        fields=['first_abs_net','max_abs_net','max_abs_boundary_drift','max_abs_cycle_center']),indent=2))
    trial=build_knee_trial(source,standing_entries(source,'train'),BATCH)

    def measure(label,c,record=False):
        rows,rew,net,center=measure_centered(trial,c,kp,kd,CYCLES,extra_cost=path_cost,record=record,record_lanes=8)
        side=boundary_error(trial)
        order,keep,passed,loss=scores(rows,side)
        np.savez(out/f'{label}.npz',coeff=c,rows=rows,side=side,net=net,center=center,keep=keep,passed=passed,loss=loss)
        print(label,'preserved',int(keep[1:].sum()),'strict',int(passed[1:].sum()),flush=True)
        return rows,side,order,rew-loss+keep.astype(float)

    # Each branch sees antithetic draws; slots 0/31 are the reference and an interpolation.
    archive=[]
    for u in range(6):
        if u:
            ticks=(73,88) if u%2 else (65,70)
            trial.replay_entries(source,[(lane,t-int(source['warmup'])) for lane in (0,1) for t in ticks])
        check_standing_entries(trial)
        old=[m.detach().clone() for m in means]
        noises=[torch.randn((5,30),generator=rng) for _ in means]
        draws=[m+torch.cat((n,-n)) for m,n in zip(old,noises)]
        groups=[feasible(base+radius*STD*z.numpy().reshape(10,5,6)) for radius,z in zip(RADII,draws)]
        middle=feasible(base+.5*RADII[0]*STD*draws[0][0].numpy().reshape(1,5,6))
        c=np.concatenate([base[None],*groups,middle])
        rows,side,order,rewards=measure(f'ppo-{u+1}',c)
        archive.append((c,order[order!=0]))
        for j in range(3):
            ret=rewards[1+10*j:11+10*j]
            update_mean(means[j],opts[j],draws[j],old[j],torch.as_tensor(ret,dtype=torch.float32))
    finalists=[base]
    for m,radius in zip(means,RADII):
        finalists.append(feasible(base+radius*STD*m.detach().numpy().reshape(1,5,6))[0])
    # Cover both banks and all updates using their local rankings.
    for indices in zip(*(o for _,o in archive)):
        for (c,_),i in zip(archive,indices):
            if len(finalists)<BATCH and not any(np.array_equal(c[i],x) for x in finalists):
                finalists.append(c[i])
        if len(finalists)==BATCH:
            break
    c=np.stack(finalists)
    trial.replay_entries(source,standing_entries(source,'select'))
    entries=check_standing_entries(trial)
    rows,side,order,_=measure('selection',c)
    np.testing.assert_allclose(rows[0],prior_rows,atol=1e-6,rtol=0)
    np.testing.assert_allclose(side[:,0],prior_side,atol=1e-6,rtol=0)
    finish(out, c, rows, side, order, trial, source, kp, kd, entries, measure)


def finish(out, c, rows, side, order, trial, source, kp, kd, entries, measure):
    i=int(order[order!=0][0])
    report(out/'selection.csv',rows,side)
    _,keep,passed,_=scores(rows,side)
    dec=dict(index=i,preserved_new=int(keep[1:].sum()),selection_pass=bool(passed[i]),holdout=None)
    pair=np.tile(c[[0,i]],(BATCH//2,1,1))
    observed,ys,_,_=measure('replay',pair,True)
    np.testing.assert_allclose(observed[:2],rows[[0,i]],rtol=0,atol=1e-6)
    np.testing.assert_allclose(ys[:,:2],side[:,[0,i]],rtol=0,atol=1e-6)
    for j,name in enumerate(('before','after')):
        sl=slice(j*4,j*4+4)
        streams={k:np.asarray(v)[:,sl] for k,v in trial.recording.items()}
        np.savez_compressed(out/f'{name}-trace.npz',state=trial.history[:,sl],heading=trial.h[sl],entries=trial.entries,
                            idle_ticks=[e['idle_tick'] for e in entries],links=[link.name for link in trial.plant.robot.links],
                            half_goal_rad=tables(pair[j:j+1])[0,:PERIOD//2],**streams)
    if passed[i]:
        trial.replay_entries(source,standing_entries(source,'knee_holdout'))
        check_standing_entries(trial)
        hr,hy,_,_=measure('holdout',pair)
        dec['holdout']=bool(scores(hr,hy)[2][1])
        if dec['holdout']:
            save_gait(out/'selected.npz',c[i],kp[i],kd[i])
    (out/'decision.json').write_text(json.dumps(dec,indent=2))
    print(dec,flush=True)


if __name__=='__main__':
    main()
