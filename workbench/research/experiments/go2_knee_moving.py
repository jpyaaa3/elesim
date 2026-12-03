"""Fit the knee-height objective starting from a moving Home-backward CTS gait."""
from hashlib import sha256
import json

import numpy as np
import torch

from go2_cts_half_stride_ppo import BATCH, PERIOD, feasible
from go2_half_stride_clearance import FIELDS, MIN_SPEED, TRAIN_CYCLES, save_table
from go2_half_stride_heading import update_mean
from go2_half_stride_knee_height import MIN_KNEE, TARGET_KNEE
from go2_half_stride_refine import entries_for
from go2_knee_seed import moving_seeds


HEIGHT_FIELDS = ('initial_min_m', 'full_min_m', 'full_below_15_samples',
                 'cycle2_fl_min_m', 'cycle2_fr_min_m', 'cycle2_below_15_samples',
                 'cycle2_q10_m', 'cycle2_mean_m')
K = len(FIELDS)


def _measure(trial, coeff, cycles):
    _, gait = trial.measure(coeff, cycles, knee_metrics=True)
    # Include time zero in the strict audit, and the 0.48 s boundary in
    # cycle 2+. One violation sample means at least one of the two legs is low.
    gap = np.minimum(trial.knee_sole, trial.knee_floor)
    if len(gap) != 2 * PERIOD * cycles + 1:
        raise ValueError('Expected a t=0 sample and both 100 Hz physics steps per tick')
    low = gap.min(axis=2)
    tail = gap[2 * PERIOD:]
    tail_low = low[2 * PERIOD:]
    extra = np.column_stack((low[0], low.min(0), (low < MIN_KNEE).sum(0),
                             tail.min(0), (tail_low < MIN_KNEE).sum(0),
                             np.quantile(tail_low, .10, axis=0), tail_low.mean(0)))
    rows = np.concatenate((gait, extra.reshape(len(coeff), 4, -1)), axis=2)
    speed = -rows[:, :, 1]
    min_gap = rows[:, :, K+3:K+5].min(axis=2)
    # Keep a gradient toward walking speed even before all four lanes qualify.
    reward = (8 * rows[:, :, 0] / cycles - 5 * np.maximum(0., MIN_SPEED - speed)
              - 1.2 * abs(.8 - speed) - .45 * np.log1p(rows[:, :, 4])
              - 22 * np.maximum(0., MIN_KNEE - min_gap)
              - 7 * np.maximum(0., TARGET_KNEE - rows[:, :, K+6])
              - .6 * rows[:, :, K+5] / len(tail)
              - .12 * np.log1p(rows[:, :, 6]) - .08 * np.log1p(rows[:, :, 9])
              - .08 * abs(rows[:, :, 11]))
    return rows, .55 * reward.min(axis=1) + .45 * reward.mean(axis=1)


def _rank(row, cycles, speed_floor=MIN_SPEED):
    speed = (-row[:, 1]).min()
    contacts = row[:, 4].max()
    gap = row[:, K+3:K+5].min()
    speed_loss = max(0., speed_floor - speed)
    return (cycles - row[:, 0].min(), speed_loss > 0 or contacts > 0,
            speed_loss / speed_floor + .16 * np.log1p(contacts),
            max(0., MIN_KNEE - gap), -min(TARGET_KNEE, row[:, K+6].min()),
            row[:, K+5].max(), abs(.8-speed) + .01*row[:, 9].max() + .02*row[:, 6].max())


def _frontier(archive, count):
    # Retain slower high-clearance predecessors for exploration. The decision
    # on the independent 30-cycle selection split uses only the .64 m/s gate.
    orders = [sorted(archive, key=lambda entry: _rank(entry[1], TRAIN_CYCLES, floor))
              for floor in (MIN_SPEED, .58, .48)]
    result, seen = [], set()
    for group in zip(*orders):
        for entry in group:
            key = entry[0].tobytes()
            if key not in seen:
                result.append(entry)
                seen.add(key)
                if len(result) == count:
                    return result
    return result


def fit_moving(trial, source, initial, out, mean, opt):
    """Fit on four moving starts and lock one table on four separate starts."""
    out.mkdir(exist_ok=True, parents=True)
    seed = 20261208
    rng = torch.Generator().manual_seed(seed)
    train = entries_for(source, 'train')
    select = entries_for(source, 'select')
    if set(train) & set(select):
        raise ValueError('Moving training and selection entries overlap')
    trial.replay_entries(source, train)
    metadata = dict(seed=seed, train_entries=train, select_entries=select,
                    physics_hz=100, train_cycles=TRAIN_CYCLES, select_cycles=30,
                    speed_floor_mps=MIN_SPEED, knee_floor_m=MIN_KNEE, knee_target_m=TARGET_KNEE,
                    fields=FIELDS+HEIGHT_FIELDS, cycle2_start_sample=2*PERIOD,
                    source_sha256={k: sha256(np.ascontiguousarray(source[k])).hexdigest()
                                   for k in ('actions','loads','windows')},
                    initial_sha256=sha256(np.ascontiguousarray(initial)).hexdigest())
    (out/'settings.json').write_text(json.dumps(metadata, indent=2))
    archive = []

    def sample(label, coeff):
        rows, rewards = _measure(trial, coeff, TRAIN_CYCLES)
        np.savez(out/f'{label}.npz', coeff=coeff, rows=rows, returns=rewards)
        archive.extend(zip(coeff.copy(), rows.copy()))
        best = min(range(len(rows)), key=lambda i: _rank(rows[i], TRAIN_CYCLES))
        row = rows[best]
        print('moving', label, best, 'cycles', row[:, 0].min(), 'slowest', -row[:, 1].max(),
              'full_min', row[:, K+1].min(), 'cycle2_min', row[:, K+3:K+5].min(),
              'nonfoot_samples', row[:, 4].max(), flush=True)
        return rewards

    seeds = feasible(moving_seeds(source, initial))
    sample('seed', np.concatenate(([initial], seeds[:-1])))
    scale = np.array([[.025,.075,.075,.023,.055,.060], [.018,.052,.055,.020,.044,.048],
                      [.018,.052,.055,.020,.044,.048], [.012,.031,.032,.012,.028,.030],
                      [.012,.031,.032,.012,.028,.030]])
    for generation in range(2):
        parents = np.stack([e[0] for e in _frontier(archive, 8)] * 4)
        coeff = feasible(parents + scale*torch.randn((BATCH,5,6), generator=rng).numpy())
        if generation == 0:
            coeff[0] = seeds[-1]
        sample(f'explore-{generation+1}', coeff)

    anchor = _frontier(archive, 1)[0][0]
    # The caller can reuse the plant and optimizer from the standing fit. A
    # new population has its own policy mean and Adam moments.
    with torch.no_grad():
        mean.zero_()
    opt.state.pop(mean, None)
    for update in range(3):
        old = mean.detach().clone()
        samples = old + torch.randn((BATCH, 30), generator=rng)
        coeff = feasible(anchor + .68*scale*samples.numpy().reshape(BATCH,5,6))
        rewards = sample(f'ppo-{update+1}', coeff)
        update_mean(mean, opt, samples, old, torch.as_tensor(rewards, dtype=torch.float32))
    center = feasible(anchor + .68*scale*mean.detach().numpy().reshape(1,5,6))[0]
    finalists = [initial, center]
    for coeff, _ in _frontier(archive, BATCH):
        if not any(np.array_equal(coeff, used) for used in finalists):
            finalists.append(coeff)
        if len(finalists) == BATCH:
            break
    finalists = np.stack(finalists)
    if len(finalists) != BATCH:
        raise ValueError('Fewer than 32 distinct finalists for the Genesis batch')
    np.savez(out/'shortlist.npz', coeff=finalists)
    trial.replay_entries(source, select)
    rows, rewards = _measure(trial, finalists, 30)
    chosen = min(range(BATCH), key=lambda i: _rank(rows[i], 30))
    np.savez(out/'selection.npz', coeff=finalists, rows=rows, returns=rewards,
             selected_index=chosen, entries=select)
    selected = finalists[chosen]
    save_table(out/'selected.npz', selected)
    print('moving selection', chosen, 'minimum speed', -rows[chosen,:,1].max(),
          'cycle2 minimum', rows[chosen,:,K+3:K+5].min(), flush=True)
    return selected
