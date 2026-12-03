"""Fit and independently replay a fixed Home-backward gait with a front-knee floor."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, PERIOD, feasible, tables
from go2_half_stride_clearance import FIELDS, MIN_SPEED, TRAIN_CYCLES, save_table
from go2_half_stride_heading import update_mean
from go2_half_stride_refine import entries_for

MIN_KNEE = .15
TARGET_KNEE = .20
KNEE_FIELDS = ('fl_min_sole_m', 'fr_min_sole_m', 'fl_min_ground_m', 'fr_min_ground_m',
               'below_15_samples', 'fl_mean_sole_m', 'fr_mean_sole_m', 'mean_20_deficit_m')


def observe(trial, coeff, cycles, *, record=False, record_lanes=8, tracking_gains=None, startup_goals=None, phase_probe=None):
    _, gait = trial.measure(coeff, cycles, record=record, knee_metrics=True, record_lanes=record_lanes,
                            tracking_gains=tracking_gains, startup_goals=startup_goals, phase_probe=phase_probe)
    sole, ground = trial.knee_sole, trial.knee_floor
    clearance = np.minimum(sole, ground)
    below = (clearance.min(axis=2) < MIN_KNEE).sum(axis=0)
    mean_deficit = np.maximum(0., TARGET_KNEE-clearance).mean(axis=(0, 2))
    height = np.column_stack((sole.min(0), ground.min(0), below, sole.mean(0), mean_deficit))
    batch = len(coeff)
    rows = np.concatenate([gait, height.reshape(batch, 4, -1)], axis=-1)

    completed = gait[:, :, 0] / cycles
    backward = -gait[:, :, 1]
    lowest = clearance.min(axis=(0, 2)).reshape(batch, 4)
    floor_deficit = np.maximum(0., MIN_KNEE-lowest)
    # The worst physical sample and duration below the floor matter independently.
    # Standing still earns the full speed deficit, even with perfect clearance.
    reward = (4*completed - 4*abs(.8-backward) - 55*floor_deficit
              - 9*mean_deficit.reshape(batch, 4) - 1.2*below.reshape(batch, 4)/len(sole)
              - .28*np.log1p(gait[:, :, 4]) - .14*np.log1p(gait[:, :, 6])
              - .12*np.log1p(gait[:, :, 9]) - .3*abs(gait[:, :, 11]))
    return rows, .5*(reward.min(axis=1)+reward.mean(axis=1))


def rank(rows, cycles):
    done, speed = rows[:, 0].min(), (-rows[:, 1]).min()
    low = rows[:, len(FIELDS):len(FIELDS)+4].min()
    hits = rows[:, 4].max()
    # Rank complete, knee-compliant movement first. Stillness cannot pass as walking.
    deficit = max(0., MIN_KNEE-low)
    speed_deficit = max(0., MIN_SPEED-speed)
    support_fraction = hits/(2*PERIOD*cycles)
    return (cycles-done, support_fraction>.05, support_fraction if support_fraction>.05 else 0.,
            deficit > 0, deficit + .03*speed_deficit if deficit else 0.,
            hits > 0, speed_deficit,
            np.abs(rows[:, 1]+.8).max() + .018*rows[:, 9].max()
            + .025*rows[:, 6].max() + .12*abs(rows[:, 11]).max() + rows[:, -1].mean())


def show(label, rows, cycles):
    best = min(range(len(rows)), key=lambda i: rank(rows[i], cycles))
    r = rows[best]
    print(label, 'best',best,'cycles',int(r[:, 0].min()),'speed',np.round(-r[:, 1],3),
          'knees_m',round(r[:,len(FIELDS):len(FIELDS)+4].min(),4),
          'hit_samples',int(r[:,4].max()), 'tail_yaw_deg', round(r[:,9].max(),2),flush=True)


def search(trial, old_coeff, out, mean, opt, updates, seed, full_body):
    from go2_knee_seed import knee_seeds, trot_seeds

    rng = torch.Generator().manual_seed(seed)
    seeds = feasible(trot_seeds(old_coeff) if full_body else knee_seeds(old_coeff))
    if seeds.shape != (BATCH, 5, 6):
        raise ValueError('Expected 32 seeds for the parallel Genesis plant')
    archive = []
    def sample(label, coeff):
        rows, rewards = observe(trial, coeff, TRAIN_CYCLES)
        np.savez(out/f'{label}.npz', coeff=coeff, rows=rows, rewards=rewards)
        show(label,rows,TRAIN_CYCLES)
        archive.extend((rank(r,TRAIN_CYCLES), c.copy()) for c,r in zip(coeff,rows))
        archive.sort(key=lambda item:item[0])
        return rewards

    sample('geometry-seeds',seeds)
    if not full_body:
        sample('full-body-seeds',feasible(trot_seeds(old_coeff)))
    # Search around the measured motion before local PPO; changes to the required
    # posture can move the useful joint trajectory far away from the old one.
    scale = np.array([[.055,.13,.14,.04,.10,.12],
                      [.035,.10,.10,.035,.09,.10],
                      [.035,.10,.10,.035,.09,.10],
                      [.025,.055,.055,.02,.05,.05],
                      [.025,.055,.055,.02,.05,.05]])
    for generation in range(4):
        roots = np.stack([c for _,c in archive[:8]]*4)
        noise = torch.randn((BATCH,5,6),generator=rng).numpy()
        sample(f'explore-{generation+1:02d}',feasible(roots+scale*noise))
    initial=archive[0][1]
    for update in range(1,updates+1):
        old=mean.detach().clone()
        samples=old+torch.randn((BATCH,30),generator=rng)
        coeff=feasible(initial+.45*scale*samples.numpy().reshape(BATCH,5,6))
        rewards=sample(f'ppo-{update:02d}',coeff)
        update_mean(mean,opt,samples,old,torch.as_tensor(rewards,dtype=torch.float32))
    center=feasible(initial[None]+.45*scale*mean.detach().numpy().reshape(1,5,6))[0]
    np.savez(out/'shortlist.npz', coeff=np.stack([center]+[c for _,c in archive[:BATCH-1]]))


def fit_from_standing(trial, source, initial, out, mean, opt, seed):
    """Fit on training entries only, starting with measured loaded standing commands."""
    from go2_knee_seed import idle_seeds
    out.mkdir(exist_ok=True)
    rng=torch.Generator().manual_seed(seed)
    archive=[]

    def sample(label, coeff, first=0):
        rows,returns=observe(trial,coeff,TRAIN_CYCLES)
        # Reject support by another link as a way to prop up both front knees.
        hits=rows[:,:,4]
        returns -= 6*(.5*hits.mean(1)+.5*hits.max(1))/(2*TRAIN_CYCLES*PERIOD)
        returns -= .35*np.log1p(hits.max(1))
        archive.extend((rank(r,TRAIN_CYCLES),c.copy()) for r,c in zip(rows[first:],coeff[first:]))
        archive.sort(key=lambda item:item[0])
        np.savez(out/f'{label}.npz',coeff=coeff,rows=rows,returns=returns)
        show(label,rows[first:],TRAIN_CYCLES)
        return returns

    seeds=feasible(idle_seeds(source,initial))
    sample('standing-preload',seeds,first=1)
    scale=np.array([[.022,.065,.055,.026,.075,.060],
                    [.025,.070,.065,.025,.065,.065],
                    [.025,.070,.065,.025,.065,.065],
                    [.012,.025,.025,.012,.025,.025],
                    [.012,.025,.025,.012,.025,.025]])
    for generation in range(6):
        base=np.stack([c for _,c in archive[:8]]*4)
        noise=torch.randn((BATCH,5,6),generator=rng).numpy()
        sample(f'standing-search-{generation+1:02d}',feasible(base+noise*scale))
    anchor=archive[0][1]
    for update in range(6):
        old=mean.detach().clone()
        samples=old+torch.randn((BATCH,30),generator=rng)
        coeff=feasible(anchor+.65*scale*samples.numpy().reshape(BATCH,5,6))
        returns=sample(f'standing-ppo-{update+1:02d}',coeff)
        update_mean(mean,opt,samples,old,torch.as_tensor(returns,dtype=torch.float32))
    center=feasible(anchor+.65*scale*mean.detach().numpy().reshape(1,5,6))[0]
    return np.stack([center]+[c for _,c in archive[:BATCH-1]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','initial','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('phase',choices=('train','select','evaluate','cts','tracking'))
    parser.add_argument('--updates',type=int,default=8)
    parser.add_argument('--seed',type=int,default=20261205)
    parser.add_argument('--full-body-seeds',action='store_true',
                        help='Retarget the stance and swing of both leg pairs before fitting')
    parser.add_argument('--tracking-reference',type=Path,
                        help='Include the saved fixed-gain gait and phase-shifted variants in tracking training')
    args=parser.parse_args()
    if args.tracking_reference is not None and args.phase not in ('tracking','cts'):
        parser.error('--tracking-reference requires the tracking or cts phase')
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    with np.load(args.initial) as d:
        initial=d['coeff']
        baseline_gains=(float(d['kp']),float(d['kd'])) if 'kp' in d and 'kd' in d else (20.,.5)
    with np.load(args.source) as d: source=dict(d)
    split={'train':'train','select':'select','evaluate':'knee_holdout','cts':'fresh','tracking':'train'}[args.phase]
    mean=torch.nn.Parameter(torch.zeros(30))
    opt=torch.optim.Adam([mean],lr=.13)
    from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
    entries = entries_for(source,'train') if args.phase=='cts' else standing_entries(
        source,'train' if args.phase=='select' else split)
    trial=build_knee_trial(source,entries,2 if args.phase=='evaluate' else BATCH)
    if args.phase=='tracking':
        from go2_knee_tracking_fit import fit_tracking
        fit_tracking(trial,source,initial,out/'tracking-fit',reference=args.tracking_reference,baseline_gains=baseline_gains)
        return
    if args.phase not in ('cts','select'):
        info=check_standing_entries(trial)
        (out/f'{split}-entries.json').write_text(json.dumps(info,indent=2))
    if args.phase=='train':
        (out/'settings.json').write_text(json.dumps(dict(min_knee_m=MIN_KNEE, target_knee_m=TARGET_KNEE,
            min_speed_mps=MIN_SPEED, source=str(args.source), initial=str(args.initial),
            seed=args.seed, updates=args.updates, physics_hz=100, period_s=.48,
            full_body_seeds=args.full_body_seeds),indent=2))
        search(trial,initial,out,mean,opt,args.updates,args.seed,args.full_body_seeds)
    elif args.phase=='select':
        from go2_knee_seed import idle_seeds
        with np.load(out/'shortlist.npz') as d: shortlist=d['coeff']
        check_standing_entries(trial)
        preloaded=fit_from_standing(trial,source,initial,out/'preload-fit',mean,opt,args.seed+1)
        np.savez(out/'preload-fit'/'shortlist.npz',coeff=preloaded)
        trial.replay_entries(source,standing_entries(source,'select'))
        (out/'select-entries.json').write_text(json.dumps(check_standing_entries(trial),indent=2))
        best=None
        for label,coeff,first in [('ppo',shortlist,0),('idle',feasible(idle_seeds(source,initial)),1),
                                  ('preloaded-ppo',preloaded,0)]:
            rows,rewards=observe(trial,coeff,30)
            np.savez(out/f'selection-{label}.npz',coeff=coeff,rows=rows,rewards=rewards)
            chosen=min(range(first,len(rows)),key=lambda i:rank(rows[i],30))
            candidate=(rank(rows[chosen],30),label,chosen)
            if best is None or candidate<best:
                best=candidate
                save_table(out/'selected.npz',coeff[chosen])
            show(label,rows[chosen:chosen+1],30)
        print('selected',best,flush=True)
    else:
        with np.load(out/'selected.npz') as d: chosen=d['coeff']
        candidates=[initial,chosen]
        labels=['old','new']
        if args.phase=='cts':
            from go2_knee_moving import fit_moving
            moving_path=out/'moving-fit'
            moving_path.mkdir(exist_ok=True)
            candidates.append(fit_moving(trial,source,initial,moving_path,mean,opt))
            labels.append('moving')
            trial.replay_entries(source,entries_for(source,'fresh'))
        coeff=np.stack(candidates+[chosen]*(trial.batch-len(candidates)))
        rows,_=observe(trial,coeff,30,record=True,record_lanes=len(candidates)*4)
        np.testing.assert_allclose(trial.history[0,:4],trial.history[0,4:8],atol=1e-6,rtol=0)
        with (out/f'{args.phase}-comparison.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['table','teacher_lane','entry_tick',*FIELDS,*KNEE_FIELDS,
                             'min_knee_from_cycle_2_m',
                             'passes_30_cycle_knee_floor','also_passes_speed_and_contact'])
            for idx,label in enumerate(labels):
                subset=slice(4*idx,4*idx+4)
                after_first=np.minimum(trial.knee_sole[2*PERIOD:,subset],
                                       trial.knee_floor[2*PERIOD:,subset]).min(axis=(0,2))
                for (lane,tick),r,settled_low in zip(trial.entries,rows[idx],after_first):
                    passes = r[0]==30 and r[len(FIELDS)+4]==0
                    writer.writerow([label,lane,tick,*r,settled_low,passes,
                                     passes and -r[1]>=MIN_SPEED and r[4]==0])
                data={key:np.asarray(v)[:,subset] for key,v in trial.recording.items()}
                np.savez_compressed(out/f'{args.phase}-{label}.npz',state=trial.history[:,subset],
                      entries=trial.entries, heading=trial.h[subset],links=[link.name for link in trial.plant.robot.links],
                      half_goal_rad=tables(coeff[idx:idx+1])[0,:PERIOD//2],**data)
                show(label,rows[idx:idx+1],30)
        if args.phase=='cts':
            from go2_knee_tracking_fit import fit_tracking
            fit_tracking(trial,source,initial,out/'tracking-fit',reference=args.tracking_reference,baseline_gains=baseline_gains)

if __name__=='__main__':
    main()
