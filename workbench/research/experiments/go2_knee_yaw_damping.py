"""Screen independent joint damping on fixed, mirrored Home-backward gait tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from go2_cts_half_stride_ppo import BATCH, PERIOD, tables
from go2_half_stride_clearance import FIELDS, MIN_SPEED
from go2_half_stride_knee_height import MIN_KNEE
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import (
    DRIFT, NET, SWING, MAX_BOUNDARY_DRIFT_DEG, MAX_CYCLE_NET_DEG, MIN_SWING_FRACTION,
    TRACKING_FIELDS, measure, passes_gait, passes_tracking, rank,
)

FACTORS = np.array([.6, .8, 1., 1.2, 1.4, 1.6, 2., 2.4])
TRAIN_PACE = .60
TRAIN_FAMILIES = {
    'launch_phase': ('incumbent-phase',),
    'geometry': ('loaded-ik', 'reach-interpolation'),
    'search': tuple(f'search-{i}' for i in range(1, 6)),
    'ppo': tuple(f'ppo-{i}' for i in range(1, 5)),
}


def training_parents(directory, incumbent):
    """Keep the incumbent and leading physically viable tables from distinct search families."""
    settings = json.loads((directory/'settings.json').read_text())
    if tuple(settings['fields']) != tuple(TRACKING_FIELDS):
        raise ValueError('Expected strict-yaw training row schema')
    candidates = []
    for family, checkpoints in TRAIN_FAMILIES.items():
        for checkpoint in checkpoints:
            with np.load(directory/f'{checkpoint}.npz') as data:
                for i, rows in enumerate(data['rows']):
                    if passes_gait(rows, 8, TRAIN_PACE).all():
                        candidates.append((rank(rows, 8), family, checkpoint, i,
                                           data['coeff'][i], float(data['kp'][i]), float(data['kd'][i])))
    candidates.sort(key=lambda item:item[0])
    parents = [('incumbent','incumbent',-1,*incumbent)]
    families = set()
    for distinct_family in (True, False):
        for _, family, label, i, coeff, kp, kd in candidates:
            if distinct_family and family in families:
                continue
            if any(np.array_equal(coeff,parent[3]) for parent in parents):
                continue
            parents.append((family, label, i, coeff, kp, kd))
            families.add(family)
            if len(parents)==4:
                return parents
    raise ValueError('Fewer than three distinct physical training tables at the parent pace')


def read_gait(path, default_gains=None):
    with np.load(path) as data:
        coeff = data['coeff']
        np.testing.assert_allclose(tables(coeff[None])[0,:PERIOD//2], data['half_goal_rad'],
                                   atol=1e-9,rtol=0)
        if 'kp' in data and 'kd' in data:
            return coeff,float(data['kp']),float(data['kd'])
        if default_gains is None:
            raise ValueError(f'Missing tracking gains: {path}')
        return coeff,*default_gains


def save_gait(path, coeff, kp, kd):
    np.savez(path,coeff=coeff, kp=kp, kd=kd, half_goal_rad=tables(coeff[None])[0,:PERIOD//2])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','old_initial','reference','strict_run','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if any((out/name).exists() for name in ('settings.json','selection.npz','decision.json','selected.npz')):
        parser.error('Choose a fresh output directory to preserve prior evidence')
    with np.load(args.source) as data:
        source=dict(data)
    old=read_gait(args.old_initial,(20.,.5))
    reference=read_gait(args.reference)
    parents=training_parents(args.strict_run,reference)
    coeff=np.repeat(np.stack([parent[3] for parent in parents]),len(FACTORS),axis=0)
    kp=np.repeat([parent[4] for parent in parents],len(FACTORS))
    kd=np.concatenate([parent[5]*FACTORS for parent in parents])
    mappings=[dict(family=family,checkpoint=label,index=i,kp=k,base_kd=d)
              for family,label,i,_,k,d in parents]
    settings={key:str(value) for key,value in vars(args).items()}
    settings.update(parents=mappings,kd_factors=FACTORS.tolist(),parent_pace_mps=TRAIN_PACE,
                    min_speed_mps=MIN_SPEED,min_knee_m=MIN_KNEE,min_swing_fraction=MIN_SWING_FRACTION,
                    max_cycle_net_deg=MAX_CYCLE_NET_DEG,max_boundary_drift_deg=MAX_BOUNDARY_DRIFT_DEG,
                    fields=TRACKING_FIELDS,cycles=30)
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    print('training parents',mappings,flush=True)

    trial=build_knee_trial(source,standing_entries(source,'select'),BATCH)
    (out/'select-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))
    rows,_=measure(trial,coeff,kp,kd,30)
    eligible=passes_tracking(rows,30).all(axis=1)
    gait_ok=passes_gait(rows,30).all(axis=1)
    winners=np.flatnonzero(eligible)
    viable=np.flatnonzero(gait_ok)
    best=min(winners,key=lambda i:rank(rows[i],30)).item() if len(winners) else None
    diagnostic=min(viable,key=lambda i:rank(rows[i],30)).item() if len(viable) else None
    np.savez(out/'selection.npz',coeff=coeff,kp=kp,kd=kd,rows=rows,eligible=eligible,physical=gait_ok)
    with (out/'matched-controls.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['parent','checkpoint','parent_index','factor','kp','kd','completed_min','speed_min_mps',
                         'min_knee_m','max_nonfoot_samples','min_swing_fraction','physical','strict_pass',
                         'max_abs_net_deg','max_abs_boundary_deg','net_change_vs_1x_deg','drift_change_vs_1x_deg'])
        control=int(np.flatnonzero(FACTORS==1.)[0])
        for i,r in enumerate(rows):
            parent,j=divmod(i,len(FACTORS))
            one=rows[parent*len(FACTORS)+control]
            net,drift=r[:,NET].max(),r[:,DRIFT].max()
            writer.writerow([parent,parents[parent][1],parents[parent][2],FACTORS[j],kp[i],kd[i],r[:,0].min(),
                             -r[:,1].max(),r[:,len(FIELDS):len(FIELDS)+4].min(),r[:,4].max(),r[:,SWING].min(),
                             gait_ok[i],eligible[i],net,drift,net-one[:,NET].max(),drift-one[:,DRIFT].max()])
    decision=dict(selection_passed=best is not None,selection_eligible_count=len(winners),
                  physical_count=len(viable),best_physical_diagnostic_index=diagnostic,
                  selection_winner_index=best,holdout_passed=None,accepted=False)
    if diagnostic is not None:
        save_gait(out/'best-physical-diagnostic.npz',coeff[diagnostic],kp[diagnostic],kd[diagnostic])
    (out/'decision.json').write_text(json.dumps(decision,indent=2))
    print('selection',decision,flush=True)
    if best is None:
        return
    winner=(coeff[best].copy(),float(kp[best]),float(kd[best]))
    save_gait(out/'selection-candidate.npz',*winner)
    trial.replay_entries(source,standing_entries(source,'knee_holdout'))
    (out/'holdout-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))
    # Compare at the exact same starting states. Only the locked winner decides acceptance.
    for i,gait in enumerate([old,reference,winner]+[winner]*(BATCH-3)):
        coeff[i],kp[i],kd[i]=gait
    rows,_=measure(trial,coeff,kp,kd,30,record=True,record_lanes=12)
    np.savez(out/'holdout.npz',labels=['old','incumbent','candidate'],rows=rows[:3],entries=trial.entries)
    lane=slice(8,12)
    streams={key:np.asarray(value)[:,lane] for key,value in trial.recording.items()}
    np.savez_compressed(out/'holdout-candidate-trace.npz',state=trial.history[:,lane],heading=trial.h[lane],
                        entries=trial.entries,links=[link.name for link in trial.plant.robot.links],
                        half_goal_rad=tables(winner[0][None])[0,:PERIOD//2],**streams)
    passed=bool(passes_tracking(rows[2],30).all())
    if passed:
        save_gait(out/'selected.npz',*winner)
    decision.update(holdout_passed=passed,accepted=passed)
    (out/'decision.json').write_text(json.dumps(decision,indent=2))
    print('holdout',decision,flush=True)


if __name__=='__main__':
    main()
