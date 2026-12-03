"""Evaluate fixed-gain mirrored joint targets referenced to the loaded CTS stance."""
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

import go2_flat_ab as ab
from go2_cts_half_stride_ppo import BATCH, PERIOD, REF, feasible, limits, tables
from go2_half_stride_clearance import FIELDS, MIN_SPEED
from go2_half_stride_heading import update_mean
from go2_half_stride_knee_height import KNEE_FIELDS, MIN_KNEE, observe
from go2_knee_entry import check_standing_entries, standing_entries
from go2_knee_tracking import tracking_seeds
from go2_loop_gait_metrics import MAX_BOUNDARY_DRIFT_DEG, MAX_CYCLE_NET_DEG, cycle_yaw, within_yaw_limits, yaw_gate

TRACKING_FIELDS = (*FIELDS, *KNEE_FIELDS, 'both_fronts_lift_cycle_fraction', 'max_abs_boundary_drift_deg')
SWING = TRACKING_FIELDS.index('both_fronts_lift_cycle_fraction')
NET = TRACKING_FIELDS.index('max_abs_net_deg')
DRIFT = TRACKING_FIELDS.index('max_abs_boundary_drift_deg')
MIN_SWING_FRACTION = .4


def passes_yaw(rows, cycles):
    return (rows[..., 0] == cycles) & within_yaw_limits(rows[..., NET],rows[..., DRIFT])


def passes_gait(rows, cycles, pace=MIN_SPEED):
    return ((rows[..., 0] == cycles) & (rows[..., 1] <= -pace) & (rows[..., 4] == 0)
            & (rows[..., len(FIELDS):len(FIELDS)+4].min(axis=-1) >= MIN_KNEE)
            & (rows[..., SWING] >= MIN_SWING_FRACTION))


def passes_tracking(rows, cycles):
    return passes_gait(rows, cycles) & passes_yaw(rows, cycles)


def measure(trial, coeff, kp, kd, cycles, record=False, record_lanes=8, startup_goals=None, phase_probe=None):
    rows, returns=observe(trial, coeff, cycles, record=record, record_lanes=record_lanes, tracking_gains=(kp,kd), startup_goals=startup_goals, phase_probe=phase_probe)
    # Require evidence of swing somewhere in the cycle without prescribing its phase.
    sole=trial.knee_floor[1:]-trial.knee_sole[1:]
    peak=sole.reshape(cycles,2*PERIOD,len(coeff),4,2).max(1)
    both_lift=(peak.min(-1)>.01).mean(0)
    contacts=rows[:,:,4]/(cycles*2*PERIOD)
    returns+=1.5*both_lift.min(1)-6.*contacts.max(1)
    _,net,_,_=cycle_yaw(trial.history,trial.h,period=PERIOD)
    completed=rows[:,:,0].ravel().astype(int)
    step,drift,_=yaw_gate(net,completed)
    # Both maxima use complete physical cycles and include every boundary from launch.
    rows[:,:,NET]=step.reshape(len(coeff),4)
    rows=np.concatenate([rows,both_lift[:,:,None],drift.reshape(len(coeff),4,1)],axis=2)
    over=np.maximum(rows[:,:,NET]/MAX_CYCLE_NET_DEG,rows[:,:,DRIFT]/MAX_BOUNDARY_DRIFT_DEG)
    cost=np.log1p(np.maximum(over-1.,0.))
    returns-=.5*(cost.max(axis=1)+cost.mean(axis=1))
    return rows,returns


def rank(rows,cycles):
    slowest=(-rows[:,1]).min()
    knee=rows[:,len(FIELDS):len(FIELDS)+4].min()
    support=rows[:,4].max()/(cycles*2*PERIOD)
    swing=rows[:,SWING].min()
    yaw_excess=max(0.,rows[:,NET].max()/MAX_CYCLE_NET_DEG-1.,
                   rows[:,DRIFT].max()/MAX_BOUNDARY_DRIFT_DEG-1.)
    # Keep moving gaits with both feet swinging distinct from poses which drift.
    walk_loss=max(0.,.10-slowest)/.10+max(0.,MIN_SWING_FRACTION-swing)/MIN_SWING_FRACTION
    speed_deficit=max(0.,MIN_SPEED-slowest)/MIN_SPEED
    # Training windows include acceleration. Among walking near-misses, let
    # both pace and heading improve without lowering either acceptance limit.
    tracking_cost=np.log1p(yaw_excess)+5.*speed_deficit
    return (not passes_tracking(rows,cycles).all(),cycles-rows[:,0].min(),
            support>.05,support if support>.05 else 0.,
            walk_loss>0,walk_loss,rows[:,4].max()>0,
            max(0.,MIN_KNEE-knee),tracking_cost,
            abs(.8-slowest)+.02*rows[:,9].max()+.02*rows[:,6].max())


def phase_table_seeds(coeff, count):
    """Shift the complete periodic gait in time and keep phases inside the joint limits."""
    phase=np.arange(PERIOD*64)/(PERIOD*64)
    shifted=np.repeat(coeff[None],len(phase),axis=0)
    for harmonic in (1,2):
        angle=2*np.pi*harmonic*phase[:,None]
        sin_idx,cos_idx=2*harmonic-1,2*harmonic
        shifted[:,sin_idx]=coeff[sin_idx]*np.cos(angle)-coeff[cos_idx]*np.sin(angle)
        shifted[:,cos_idx]=coeff[sin_idx]*np.sin(angle)+coeff[cos_idx]*np.cos(angle)
    shifted[0]=coeff
    lo,hi=limits()
    goals=tables(shifted)
    valid=np.flatnonzero(((goals>=lo)&(goals<=hi)).all(axis=(1,2)))
    if not len(valid) or valid[0]!=0:
        raise ValueError('Tracking reference violates joint limits at phase zero')
    idx=valid[np.arange(count)*len(valid)//count]
    return shifted[idx],phase[idx]


def fit_tracking(trial,source,old_coeff,out,*,reference=None,baseline_gains=(20.,.5)):
    out.mkdir(exist_ok=True)
    # A failed or interrupted retry cannot leave an earlier table marked as
    # accepted for this run. Legacy tables and unscored caches stay intact.
    out=Path(mkdtemp(prefix='strict-yaw-',dir=out))
    print('strict yaw tracking run',out,flush=True)
    settings=dict(max_cycle_net_deg=MAX_CYCLE_NET_DEG,max_boundary_drift_deg=MAX_BOUNDARY_DRIFT_DEG,
                  min_knee_m=MIN_KNEE,min_backward_speed_mps=MIN_SPEED,
                  min_swing_fraction=MIN_SWING_FRACTION,fields=TRACKING_FIELDS,
                  tracking_reference=str(reference) if reference is not None else None)
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    rng=torch.Generator().manual_seed(20261209)
    def enter(split):
        trial.replay_entries(source,standing_entries(source,split))
        (out/f'{split}-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))
    enter('train')
    measured=trial.plant.joints()[0][:4,ab.LEG_ORDER]
    target=np.stack([REF+.25*source['actions'][trial.warm+t-1,lane] for lane,t in trial.entries])
    coeff,kp,kd=tracking_seeds(measured,target)
    archive=[]
    def sample(label,coeff,kp,kd):
        rows,rewards=measure(trial,coeff,kp,kd,8)
        np.savez(out/f'{label}.npz',coeff=coeff,kp=kp,kd=kd,rows=rows,rewards=rewards)
        archive.extend((rank(r,8),c.copy(),p,d,r.copy()) for c,p,d,r in zip(coeff,kp,kd,rows))
        archive.sort(key=lambda item:item[0])
        i=min(range(len(rows)),key=lambda j:rank(rows[j],8))
        r=rows[i]
        print(label,'worst speed',round(-r[:,1].max(),3),'min knee',round(r[:,12:16].min(),4),
              'cycles',r[:,0].min(),'contacts',r[:,4].max(),'both lift',r[:,SWING].min(),
              'max cycle net',r[:,NET].max(),'max boundary drift',r[:,DRIFT].max(),flush=True)
        return rewards

    incumbent=None
    if reference is not None:
        with np.load(reference) as ref:
            incumbent=ref['coeff']
            if incumbent.shape!=(5,6) or not np.isfinite(incumbent).all():
                raise ValueError('Invalid tracking reference coefficients')
            np.testing.assert_allclose(ref['half_goal_rad'],tables(incumbent[None])[0,:12],atol=1e-9,rtol=0)
            ref_k,ref_d=float(ref['kp']),float(ref['kd'])
        phases,offsets=phase_table_seeds(incumbent,BATCH)
        np.save(out/'incumbent-phase-offsets.npy',offsets)
        sample('incumbent-phase',phases,np.full(BATCH,ref_k),np.full(BATCH,ref_d))
    sample('loaded-ik',feasible(coeff),kp,kd)
    seed_coeff=feasible(coeff)
    seed_kp,seed_kd=kp.copy(),kd.copy()
    # Interpolate between longer swings with reach and conservative loaded
    # stances. Include same-stiffness pairs and the adjacent stiffness setting.
    pairs=[(25,29),(27,29),(19,21),(17,21)]
    weight=np.array([.25,.40,.50,.60,.68,.75,.82,.90])
    blends=np.stack([(1-w)*seed_coeff[a]+w*seed_coeff[b] for a,b in pairs for w in weight])
    bk=np.array([(1-w)*kp[a]+w*kp[b] for a,b in pairs for w in weight])
    sample('reach-interpolation',feasible(blends),bk,.5*np.sqrt(bk/20.))
    scale=np.array([[.026,.075,.075,.03,.09,.09],[.032,.08,.08,.032,.08,.08],
                    [.032,.08,.08,.032,.08,.08],[.015,.035,.035,.015,.035,.035],
                    [.015,.035,.035,.015,.035,.035]])
    for generation in range(5):
        parents=archive[:8]*4
        base=np.stack([e[1] for e in parents])
        kp=np.array([e[2] for e in parents])
        kd=np.array([e[3] for e in parents])
        noise=torch.randn((BATCH,5,6),generator=rng).numpy()
        radius=np.ones((BATCH,1,1))
        if incumbent is not None:
            # Keep half the budget close to working tables; search finer as the
            # effects of contact and launch phase emerge on the training starts.
            radius[:BATCH//2]=.15 if generation<3 else .07
        sample(f'search-{generation+1}',feasible(base+radius*scale*noise),kp,kd)
    _,anchor,k,d,_=archive[0]
    kp,kd=np.full(BATCH,k),np.full(BATCH,d)
    with torch.enable_grad():
        mean=torch.nn.Parameter(torch.zeros(30))
        optimizer=torch.optim.Adam([mean],lr=.13)
    ppo_radius=.15 if incumbent is not None else .5
    for u in range(4):
        old=mean.detach().clone()
        z=old+torch.randn((BATCH,30),generator=rng)
        rewards=sample(f'ppo-{u+1}',feasible(anchor+ppo_radius*scale*z.numpy().reshape(BATCH,5,6)),kp,kd)
        update_mean(mean,optimizer,z,old,torch.as_tensor(rewards,dtype=torch.float32))
    enter('select')
    center=feasible(anchor+ppo_radius*scale*mean.detach().numpy().reshape(1,5,6))[0]
    anchors=[27,19,25,29]
    finalists=archive[:BATCH-1-len(anchors)]
    coeff=np.stack([center]+[e[1] for e in finalists]+list(seed_coeff[anchors]))
    kp=np.array([k]+[e[2] for e in finalists]+list(seed_kp[anchors]))
    kd=np.array([d]+[e[3] for e in finalists]+list(seed_kd[anchors]))
    if incumbent is not None:
        coeff[-1],kp[-1],kd[-1]=incumbent,ref_k,ref_d
    rows,_=measure(trial,coeff,kp,kd,30)
    eligible=passes_tracking(rows,30).all(axis=1)
    idx=min(range(BATCH),key=lambda i:rank(rows[i],30))
    np.savez(out/'selection.npz',coeff=coeff,kp=kp,kd=kd,rows=rows,idx=idx,eligible=eligible)
    decision=dict(best_index=idx,selection_eligible_count=int(eligible.sum()),
                  selection_passed=bool(eligible[idx]),holdout_passed=None,accepted=False)
    decision_path=out/'decision.json'
    decision_path.write_text(json.dumps(decision,indent=2))
    if not eligible[idx]:
        print('No candidate passed the selection gates; diagnostic rows in',out/'selection.npz',flush=True)
        return
    selected=coeff[idx].copy()
    candidate=dict(coeff=selected,half_goal_rad=tables(selected[None])[0,:12],kp=kp[idx],kd=kd[idx])
    np.savez(out/'selection-candidate.npz',**candidate)
    enter('knee_holdout')
    coeff[:]=selected
    coeff[0]=old_coeff
    kp[:],kd[:]=kp[idx],kd[idx]
    kp[0],kd[0]=baseline_gains
    labels=['old','tracking']
    if incumbent is not None and (not np.array_equal(incumbent,old_coeff) or baseline_gains!=(ref_k,ref_d)):
        coeff[2],kp[2],kd[2]=incumbent,ref_k,ref_d
        labels.append('incumbent')
    rows,_=measure(trial,coeff,kp,kd,30,record=True,record_lanes=4*len(labels))
    with (out/'comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['table','teacher_lane','entry_tick','kp','kd',*TRACKING_FIELDS,
                         'passes_height','passes_height_speed_contact','passes_yaw','passes_tracking'])
        for j,label in enumerate(labels):
            subset=slice(j*4,j*4+4)
            for (lane,t),r in zip(trial.entries,rows[j]):
                passed=r[0]==30 and r[len(FIELDS)+4]==0
                writer.writerow([label,lane,t,kp[j],kd[j],*r,passed,passed and -r[1]>=MIN_SPEED and r[4]==0,
                                 passes_yaw(r,30),passes_tracking(r,30)])
            streams={key:np.asarray(v)[:,subset] for key,v in trial.recording.items()}
            np.savez_compressed(out/f'{label}.npz',state=trial.history[:,subset],heading=trial.h[subset],
                        entries=trial.entries,links=[link.name for link in trial.plant.robot.links],
                        half_goal_rad=tables(coeff[j:j+1])[0,:12],**streams)
    accepted=bool(passes_tracking(rows[1],30).all())
    if accepted:
        np.savez(out/'selected.npz',**candidate)
    decision.update(holdout_passed=accepted,accepted=accepted)
    decision_path.write_text(json.dumps(decision,indent=2))
    print('tracking held-out speed',-rows[1,:,1],'floor',rows[1,:,12:16].min(),'swing',rows[1,:,SWING],
          'max cycle net',rows[1,:,NET],'max boundary drift',rows[1,:,DRIFT],'accepted',accepted,flush=True)
