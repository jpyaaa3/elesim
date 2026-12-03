"""Train a fixed mirrored Home-backward table for launch and cycle-average heading."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, feasible
from go2_half_stride_clearance import CENTER_DEG, MIN_SPEED
from go2_half_stride_heading import update_mean
from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_tracking_fit import DRIFT, NET, TRACKING_FIELDS, passes_gait
from go2_knee_yaw_center import (
    CENTER_FIELDS, CENTER_REWARD_WEIGHTS, FIRST_NET, MAX_CENTER,
    measure_centered, passes_centered, rank_centered,
)
from go2_knee_yaw_damping import save_gait
from go2_knee_yaw_long import CYCLES, STD
from go2_knee_yaw_phase import shifted_tables
from go2_loop_gait_metrics import MAX_BOUNDARY_DRIFT_DEG, MAX_CYCLE_NET_DEG

# Physically qualified parents from the preceding TRAIN samples, including distinct
# launch-net, tail-center, worst-cycle net and boundary-drift tradeoffs.
PARENT_IDS = [(2, 12), (3, 14), (3, 13), (1, 0), (1, 7), (3, 26), (2, 1), (3, 5)]
SEED = 20261211
UPDATES = 6


def load_training_seeds(prior):
    if tuple(json.loads((prior/'settings.json').read_text())['fields']) != TRACKING_FIELDS:
        raise ValueError('Prior archive tracking fields are incompatible')
    batches = []
    for update in range(1, 4):
        with np.load(prior/f'train30-ppo-{update}.npz') as data:
            batches.append({key: data[key] for key in ('coeff', 'kp', 'kd', 'rows', 'cycle_net_deg')})
    parents = [batches[update-1]['coeff'][idx] for update, idx in PARENT_IDS]
    gains = [(batches[u-1]['kp'][i], batches[u-1]['kd'][i]) for u, i in PARENT_IDS]
    if not all(passes_gait(batches[u-1]['rows'][i], CYCLES).all() for u, i in PARENT_IDS):
        raise ValueError('A prior training parent fails the gait gates')

    # A ridge fit on earlier training starts proposes small changes for first-stride
    # yaw. Only a new 30-stride physics rollout can select one as a policy anchor.
    coeff = np.concatenate([b['coeff'] for b in batches])
    launch = np.concatenate([b['cycle_net_deg'][0] for b in batches])
    x = ((coeff - coeff.mean(axis=0)) / STD).reshape(len(coeff), -1)
    w = np.linalg.solve(x.T @ x + 4.*np.eye(x.shape[1]), x.T @ (launch - launch.mean(axis=0)))
    measured_launch = np.stack([batches[u-1]['cycle_net_deg'][0, i] for u, i in PARENT_IDS])
    direction = -np.linalg.solve(w.T @ w + .08*np.eye(4), measured_launch.T).T @ w.T
    direction = STD * np.clip(direction.reshape(-1, 5, 6), -1.5, 1.5)

    coeff = np.stack(parents)
    phase = [np.stack([shifted_tables(p, [[ticks, 0]])[0] for p in parents]) for ticks in (6, -6)]
    kp, kd = np.array(gains).T
    return (np.concatenate([coeff, *phase, feasible(coeff + direction)]),
            np.tile(kp, 4), np.tile(kd, 4), direction)


def shortlisted_samples(rows, count):
    physical = passes_gait(rows, CYCLES).all(axis=1)
    orders = [sorted(range(len(rows)), key=lambda i: rank_centered(rows[i], CYCLES))]
    for field in (FIRST_NET, MAX_CENTER, NET, DRIFT):
        orders.append(np.lexsort((rows[:, :, field].max(axis=1), ~physical)))
    result = []
    for group in zip(*orders):
        for i in group:
            if i not in result:
                result.append(int(i))
                if len(result) == count:
                    return result
    raise ValueError('Too few distinct sample indices for selection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'prior', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--resume', action='store_true', help='Validate and reuse completed training batches from an interrupted run')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.source) as data:
        source = dict(data)
    coeff, kp, kd, direction = load_training_seeds(args.prior)
    previous = json.loads((args.prior/'decision.json').read_text())['best_index']
    with np.load(args.prior/'selection.npz') as data:
        reference = (data['coeff'][previous], data['kp'][previous], data['kd'][previous])
    settings = dict(source=str(args.source), prior=str(args.prior), reference_index_in_prior=previous,
                    fields=CENTER_FIELDS, seed=SEED, cycles=CYCLES, updates=UPDATES,
                    prior_train_parents=PARENT_IDS, phase_seed_ticks=[6, -6], min_speed_mps=MIN_SPEED,
                    max_cycle_net_deg=MAX_CYCLE_NET_DEG, max_boundary_drift_deg=MAX_BOUNDARY_DRIFT_DEG,
                    max_cycle_center_deg=CENTER_DEG, target_cycle_center_deg=0.,
                    center_reward_weights=CENTER_REWARD_WEIGHTS, gaussian_std_rad=STD.tolist(),
                    branch_radius=[.85, 1.3], train_idle_ticks_by_update=[[65, 70], [73, 88]]*3)
    if args.resume:
        if (out/'decision.json').exists() or json.loads((out/'settings.json').read_text()) != json.loads(json.dumps(settings)):
            raise ValueError('Resume requires matching settings and an unfinished run')
    else:
        with (out/'settings.json').open('x') as f:
            json.dump(settings, f, indent=2)

    rng = torch.Generator().manual_seed(SEED)
    # Initialize Torch's optimizer backend before Genesis initializes LLVM/CUDA.
    means = [torch.nn.Parameter(torch.zeros(30)) for _ in range(2)]
    opts = [torch.optim.Adam([m], lr=.10) for m in means]
    trial = build_knee_trial(source, standing_entries(source, 'train'), BATCH)
    (out/'train-entries.json').write_text(json.dumps(check_standing_entries(trial), indent=2))

    def sample(label, coeff, kp, kd):
        path = out/f'{label}.npz'
        if args.resume and (label.startswith('train-') or label.startswith('ppo-')) and path.exists():
            with np.load(path) as cached:
                for key, value in (('coeff', coeff), ('kp', kp), ('kd', kd)):
                    np.testing.assert_array_equal(cached[key], value)
                print('restored', label, flush=True)
                return cached['rows'], cached['rewards']
        rows, rewards, net, center = measure_centered(trial, coeff, kp, kd, CYCLES)
        partial = out/f'{label}.partial.npz'
        np.savez(partial, coeff=coeff, kp=kp, kd=kd, rows=rows, rewards=rewards,
                 cycle_net_deg=net, cycle_center_deg=center)
        partial.replace(path)
        idx = min(range(len(rows)), key=lambda i: rank_centered(rows[i], CYCLES))
        r = rows[idx]
        print(label, 'idx', idx, 'physical', int(passes_gait(rows, CYCLES).all(axis=1).sum()),
              'first/net/center/drift', np.round(r[:, [FIRST_NET, NET, MAX_CENTER, DRIFT]].max(0), 3),
              'lateral', round(abs(r[:, 11]).max(), 3), flush=True)
        return rows, rewards

    rows, _ = sample('train-seeds', coeff, kp, kd)
    # Sweep launch corrections around the training parents on a full 30-stride horizon.
    group = len(PARENT_IDS)
    variants = np.concatenate([feasible(coeff[:group] + factor*direction)
                               for factor in (.35, .70, 1.35, 1.75)])
    r2, _ = sample('train-launch', variants, kp, kd)
    seeds = np.concatenate((coeff, variants))
    seed_rows = np.concatenate((rows, r2))
    seed_kp, seed_kd = np.tile(kp, 2), np.tile(kd, 2)
    qualified = np.flatnonzero(passes_gait(seed_rows, CYCLES).all(axis=1))
    if len(qualified) < 2:
        raise ValueError('Expected at least two physically viable ancestral training gaits')
    first = min(qualified, key=lambda i: rank_centered(seed_rows[i], CYCLES))
    second = min((i for i in qualified if not np.array_equal(seeds[i], seeds[first])),
                 key=lambda i: (seed_rows[i, :, MAX_CENTER].max(), rank_centered(seed_rows[i], CYCLES)))
    anchors = [first, second]
    width = BATCH//2
    print('PPO anchor indices', anchors, flush=True)
    pk, pd = np.repeat(seed_kp[anchors], width), np.repeat(seed_kd[anchors], width)
    archived = []
    for update in range(1, UPDATES+1):
        if update > 1:
            ticks = settings['train_idle_ticks_by_update'][update-1]
            entries = [(lane, tick-int(source['warmup'])) for lane in (0, 1) for tick in ticks]
            trial.replay_entries(source, entries)
            (out/f'train-entries-ppo-{update}.json').write_text(json.dumps(check_standing_entries(trial), indent=2))
        samples, old, draws = [], [], []
        for branch, i in enumerate(anchors):
            # Each actor samples a fixed table. The second 12 ticks of its 24-tick
            # cycle are generated by the exact joint reflection in tables().
            old.append(means[branch].detach().clone())
            noise = torch.randn((width//2, 30), generator=rng)
            z = old[-1] + torch.cat((noise, -noise))
            draws.append(z)
            samples.append(feasible(seeds[i] + settings['branch_radius'][branch]*STD*z.numpy().reshape(width, 5, 6)))
        coeff = np.concatenate(samples)
        rows, rewards = sample(f'ppo-{update}', coeff, pk, pd)
        archived.append((coeff, rows))
        for branch, (m, opt) in enumerate(zip(means, opts)):
            returns = rewards[branch*width:(branch+1)*width]
            update_mean(m, opt, draws[branch], old[branch], torch.as_tensor(returns, dtype=torch.float32))

    finalists = [reference]
    origin = ['previous 30-cycle PPO diagnostic']
    for branch, i in enumerate(anchors):
        center = feasible(seeds[i] + settings['branch_radius'][branch]*STD*means[branch].detach().numpy().reshape(1, 5, 6))[0]
        finalists.append((center, seed_kp[i], seed_kd[i]))
        origin.append(f'PPO mean, branch {branch}')
    archive_coeff, archive_rows = (np.concatenate(a) for a in zip(*archived))
    for i in shortlisted_samples(archive_rows, BATCH-len(finalists)):
        j = i % BATCH
        finalists.append((archive_coeff[i], pk[j], pd[j]))
        origin.append(f'ppo-{1+i//BATCH} sample {j}')
    coeff, pk, pd = (np.stack(v) for v in zip(*finalists))
    trial.replay_entries(source, standing_entries(source, 'select'))
    (out/'select-entries.json').write_text(json.dumps(check_standing_entries(trial), indent=2))
    rows, _ = sample('selection', coeff, pk, pd)
    new = range(1, BATCH)
    idx = min(new, key=lambda i: rank_centered(rows[i], CYCLES))
    physical = passes_gait(rows, CYCLES).all(axis=1)
    passes = passes_centered(rows, CYCLES).all(axis=1)
    decision = dict(best_index=idx, reference_index=0, best_source=origin[idx], origins=origin,
                    seed_anchor_indices=[int(i) for i in anchors], new_physical_count=int(physical[1:].sum()),
                    new_pass_count=int(passes[1:].sum()), new_candidate_count=len(new),
                    selection_passed=bool(passes[idx]), holdout_passed=None, accepted=False)
    if passes[idx]:
        trial.replay_entries(source, standing_entries(source, 'knee_holdout'))
        (out/'holdout-entries.json').write_text(json.dumps(check_standing_entries(trial), indent=2))
        holdout, _ = sample('holdout', coeff, pk, pd)
        passed = bool(passes_centered(holdout[idx], CYCLES).all())
        decision.update(holdout_passed=passed, accepted=passed)
        if passed:
            save_gait(out/'selected.npz', coeff[idx], pk[idx], pd[idx])
    (out/'decision.json').write_text(json.dumps(decision, indent=2))
    print('decision', {k:v for k,v in decision.items() if k != 'origins'}, flush=True)


if __name__ == '__main__':
    main()
