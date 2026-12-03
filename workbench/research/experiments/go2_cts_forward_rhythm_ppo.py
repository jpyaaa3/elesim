"""Train or evaluate a phase-shared residual for forward/backward and left/right CTS walking."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from go2_cts_forward_rhythm import WALK_CASES, ForwardRhythmActor, walking_terms, step_predictions, support_at_stop
from go2_cts_pilot_scores import analyze
from go2_cts_ppo import Agent, optimize
from go2_cts_rollout import Plant, collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initial', type=Path, help='CTS checkpoint containing actor state dict')
    parser.add_argument('output', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--reward', choices=('baseline', 'diagonal'), default='diagonal',
                        help='Both use motion and stance slip; diagonal adds contact coordination')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--training-seed', type=int, help='Override the policy training seed')
    parser.add_argument('--updates', type=int, default=8, help='Total updates including resumed ones')
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    if args.training_seed is not None:
        cfg['training_seed'] = args.training_seed
    cfg.update(walking_cases=WALK_CASES, heading_gain=2., reward=args.reward,
               contact_observation_version=1, slip_weight=1., diagonal_weight=2.)
    identity = dict(initial_sha256=sha256(args.initial.read_bytes()).hexdigest(), config=cfg)
    torch.manual_seed(cfg['training_seed'])
    agent = Agent(cfg)
    agent.actor.load_state_dict(torch.load(args.initial, map_location='cpu')['actor'])
    agent.actor = ForwardRhythmActor(agent.actor)
    agent.critic[0] = nn.Linear(225+13, 128)
    optimizer = torch.optim.Adam([
        dict(params=[*agent.actor.residual.parameters(), agent.log_std], lr=cfg['actor_lr']),
        dict(params=agent.critic.parameters(), lr=cfg['critic_lr'])])
    start = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        if checkpoint['identity'] != identity:
            raise ValueError('Checkpoint and requested training configuration differ')
        agent.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        torch.set_rng_state(checkpoint['rng'])
        start = checkpoint['update']
    if not args.evaluate and args.updates <= start:
        parser.error('Requested final update must exceed the restored update')
    args.output = args.output / args.reward
    args.output.mkdir(parents=True, exist_ok=True)
    cases = list(WALK_CASES) * (2 if args.evaluate else 1)
    seed = 97 if args.evaluate else cfg['physics_seed']
    # Genesis initializes the global RNG from the physics seed. Keep the
    # requested PPO exploration and minibatch stream independent of that.
    training_rng = torch.get_rng_state()
    plant = Plant(len(cases), physics_seed=seed)
    if args.training_seed is not None or args.resume:
        torch.set_rng_state(training_rng)

    def rollout(motion, warmup):
        return collect(plant, agent, cases, motion, 150, warmup, evaluation=args.evaluate,
                       travel_mode=0, straight_gains=(cfg['heading_gain'], .6), cross_track_gain=3.,
                       forward_rhythm=True, idle_actor=agent.actor.base)

    if args.evaluate:
        # Separate resets: fit per-command/posture/support medians on calibration
        # lanes, then apply them unchanged to two unseen initial headings per pose.
        headings = np.tile(np.repeat([-1., 1.], len(WALK_CASES)), 2)
        plant.set_heading(.13 * headings)
        calibration, _ = rollout(243, cfg['warmup_ticks'] + 15)
        _, _, reference = walking_terms(calibration)
        plant.set_heading(.06 * headings)
        data, _ = rollout(271, cfg['warmup_ticks'])
        _, rows = analyze(data, cfg['gamma'], walking_alignment=True)
        slip, coordination, events = walking_terms(data)
        support = support_at_stop(data['loads'][:2*int(data['motion'])])
        for lane, row in enumerate(rows):
            row.update(support[lane])
            group = [s for s in reference if rows[s['lane']]['pose'] == row['pose']
                     and np.array_equal(calibration['cases'][s['lane']], data['cases'][lane])]
            row.update(initial_heading_rad=float(.06*headings[lane]),
                       stance_slip_m=float(slip[:, lane].sum()),
                       coordination_credit=float(coordination[:, lane].sum()),
                       landing_prediction=step_predictions(group, events, lane))
        prefix = args.output / f'eval-{start}'
        np.savez_compressed(prefix.with_suffix('.npz'), **data, headings=.06*headings)
        np.savez_compressed(args.output / f'calibration-{start}.npz', **calibration, headings=.13*headings)
        prefix.with_suffix('.json').write_text(json.dumps(dict(identity=identity, physics_seed=seed,
                                               rows=rows, steps=events, calibration_steps=reference), indent=2))
        return

    for update in range(start+1, args.updates+1):
        motion = (230, 251, 268, 289)[(update-1)%4]
        data, records = rollout(motion, cfg['warmup_ticks'])
        reward, rows = analyze(data, cfg['gamma'], walking_alignment=True)
        slip, coordination, events = walking_terms(data)
        if any(row['fall'] for row in rows):
            raise RuntimeError(f'Fall in walking rollout {update}')
        target_distance = abs(data['cases'][:, 1]) * .02 * motion
        shaping = -cfg['slip_weight'] * slip / target_distance
        if args.reward == 'diagonal':
            shaping += cfg['diagonal_weight'] * coordination
        reward[:motion] += shaping / cfg['gamma']**np.arange(motion)[:, None]
        metrics = optimize(agent, optimizer, records, reward, cfg)
        path = args.output / f'update-{update}.pt'
        tmp = path.with_suffix('.tmp')
        torch.save(dict(identity=identity, update=update, model=agent.state_dict(),
                        optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), tmp)
        tmp.replace(path)
        print(json.dumps(dict(update=update, steps=len(events), **metrics)), flush=True)


if __name__ == '__main__':
    main()
