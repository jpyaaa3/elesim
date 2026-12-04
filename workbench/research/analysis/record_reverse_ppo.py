"""Record a frozen reverse-curriculum PPO checkpoint without training updates.

This report-only entrypoint stays outside the source-pinned task packages so
recording an active experiment never changes its plan or reward contract.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def record(args):
    import torch
    from workbench.research.experiments.hug_c.experiment import runner
    from workbench.research.experiments.hug_c.policy import export_policy, NumpyPolicy
    from workbench.research.experiments.hug_reverse_ga.prepare import save
    from workbench.research.experiments.hug_reverse_rl.data import load_plan, sha
    from workbench.research.experiments.hug_reverse_rl.experiment import create_env, resume
    from workbench.research.experiments.hug_interpolation.video import record_video

    plan, path = load_plan(args.plan)
    args.output.mkdir(parents=True, exist_ok=False)
    env = create_env(args, plan, path, args.output)
    learner = runner(env, None)
    resume(learner, env, plan, args.checkpoint)
    env.auto_reset = False
    env.scene.cameras['report'].set_pose(
        pos=(.85, -1.0, 1.25), lookat=(.35, .05, .55), up=(0., 0., 1.))
    checkpoint_sha256 = sha(args.checkpoint)
    export_policy(learner.alg.get_policy(), args.output/'policy.npz',
                  dict(env.metadata(), checkpoint_sha256=checkpoint_sha256))
    policy = NumpyPolicy(args.output/'policy.npz')
    frontier = env.schedule.frontier
    results = []
    starts = [('frontier', 'fixed', frontier), ('nominal-home', 'nominal-home', 0)]
    for label, mode, bin_index in starts:
        env.set_mode(mode, bin_index)
        obs, _ = env.reset()
        wrong = fault = success = False
        observations, actions, measured = [], [], []
        env.core.record = []
        with torch.inference_mode(), record_video(env.core, args.output/f'{label}.mp4'):
            for _ in range(env.max_episode_length):
                observations.append(obs['policy'].cpu().numpy().copy())
                action = policy(observations[-1])
                actions.append(action.copy())
                obs, _, done, _ = env.step(torch.as_tensor(action, device=env.device, dtype=torch.float32))
                measured.append(env.actual().cpu().numpy().copy())
                wrong |= bool((env.macro_wrong > 0).any())
                fault |= bool(env.fault.any())
                success |= bool(env.success.any())
                if bool(done[0]):
                    break
        result = dict(start=label, bin=bin_index if mode == 'fixed' else -1,
                      success=success and not wrong and not fault,
                      wrong_face=wrong, fault=fault, control_steps=len(actions))
        results.append(result)
        np.savez_compressed(args.output/f'{label}.npz',
                            observations=np.asarray(observations), actions=np.asarray(actions),
                            actual=np.asarray(measured), commands=np.asarray(env.core.record),
                            metadata_json=np.asarray(json.dumps(dict(result,
                                simulation_context=plan['simulation_context'],
                                checkpoint_sha256=checkpoint_sha256))))
        env.core.record = None
    report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_sha256,
                  frontier=frontier, frontier_reverse_time_s=plan['pool_ticks'][frontier]*env.s['dt'],
                  results=results, training_updates=0,
                  note='Single deterministic checkpoint demonstrations, not a success-rate evaluation.')
    save(args.output/'report.json', report)
    print(json.dumps(report), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='gpu')
    args = parser.parse_args(argv)
    args.num_envs, args.video = 1, True
    return record(args)


if __name__ == '__main__':
    raise SystemExit(main())
