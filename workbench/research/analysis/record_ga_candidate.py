"""Replay one saved GA candidate in a separate scene and record raw RGB video.

Never searches, trains, or changes the frozen GA/task source. Replays exactly
the saved valid action prefix; an unconfirmed terminal state is a failed replay.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_candidate(path, candidate, experiment):
    with np.load(path, allow_pickle=False) as data:
        if str(data['schema'].item()) != 'hug-ga-rollouts-v1':
            raise ValueError('Expected GA search rollouts')
        metadata = json.loads(str(data['metadata_json'].item()))
        actions, valid = data['actions'].copy(), data['valid'].copy()
    if metadata['simulation_context'] != experiment['simulation_context']:
        raise ValueError('Source physics context differs')
    case = next(c for c in experiment['cases'] if c['case_id'] == metadata['case']['case_id'])
    if case != metadata['case']:
        raise ValueError('Source case differs')
    if actions.ndim != 3 or actions.shape[-1] != 4 or valid.shape != actions.shape[:2]:
        raise ValueError('Invalid action/mask dimensions')
    if not 0 <= candidate < actions.shape[1]:
        raise ValueError('Candidate outside recorded population')
    mask = valid[:, candidate].astype(bool)
    length = int(mask.sum())
    if length < 1 or not mask[:length].all() or mask[length:].any():
        raise ValueError('Candidate valid prefix is not contiguous')
    sequence = actions[:length, candidate]
    if not np.isfinite(sequence).all() or np.any(abs(sequence) > 1.000001):
        raise ValueError('Invalid recorded actions')
    return case, sequence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--rollouts', type=Path, required=True)
    parser.add_argument('--candidate', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='gpu')
    parser.add_argument('--max-object-xy-mm',type=float,default=None,
                        help='Optional counterfactual bound; otherwise use the source GA constraint')
    args = parser.parse_args(argv)
    from elesim_sim.rl.trajectory import Trajectory
    from workbench.research.experiments.hug_c.configure import CHANNELS, load_experiment, sha
    from workbench.research.experiments.hug_c.experiment import create_env
    from workbench.research.experiments.hug_interpolation.video import record_video
    from .record_hug_video import position_camera
    from workbench.research.experiments.hug_ga.constraints import motion_contract,read_motion_contract,monitor_motion
    import torch

    experiment = load_experiment(args.experiment)
    case, sequence = load_candidate(args.rollouts, args.candidate, experiment)
    with np.load(args.rollouts,allow_pickle=False) as data:
        source_constraints=read_motion_contract(json.loads(str(data['metadata_json'].item())))
    constraints=(source_constraints if args.max_object_xy_mm is None else motion_contract(args.max_object_xy_mm))
    original_limit=source_constraints['max_object_xy_mm'];new_limit=constraints['max_object_xy_mm']
    if original_limit is not None and (new_limit is None or new_limit>original_limit):
        raise ValueError('Review cannot relax the recorded GA constraint')
    if original_limit is not None and args.max_object_xy_mm is not None:
        # A stricter numeric override must not silently relax an old v1
        # whole-episode bound into a v2 ground-only bound.
        constraints=dict(source_constraints,max_object_xy_mm=new_limit)
    args.output.mkdir(parents=True, exist_ok=False)
    args.video = args.output/'candidate.mp4'
    env = create_env(experiment, case, args.output, args)
    env.reset()
    view = position_camera(env)
    env.record = [env.start.detach().cpu().numpy().copy()]
    wrong = False
    done_seen = False
    with record_video(env, args.video), monitor_motion(env,constraints) as movement, torch.inference_mode():
        for action in sequence:
            _, _, done, _ = env.step(torch.as_tensor(action[None], device=env.device, dtype=torch.float32))
            wrong |= bool((env.macro_wrong > 0).any())
            if bool(done[0]) or bool(movement.violated[0]):
                done_seen = bool(done[0])
                break
    result = env.measure()
    movement_bad=bool(movement.violated[0])
    accepted = bool(done_seen and result['success'] and not result['fault'] and not wrong and not movement_bad)
    source = dict(rollouts=str(args.rollouts), sha256=sha(args.rollouts), candidate=args.candidate,
                  valid_source_actions=len(sequence))
    report = dict(schema='hug-ga-single-candidate-video', source=source, collection=result,
                  constraints=constraints,object_motion_violation=movement_bad,
                  max_object_xy_displacement_mm=float(movement.peak_mm[0]),
                  max_ground_object_xy_displacement_mm=float(movement.peak_ground_mm[0]),
                  first_object_motion_violation_tick=int(movement.first_tick[0]),
                  accepted=accepted, wrong_face_any_episode=wrong, terminal_seen=done_seen,
                  report_camera=view, optimizer_used=False, replay_count=1,
                  independent_replay_verified=False, note='One replay; three repeats required for demonstration approval')
    Trajectory(np.arange(len(env.record))*env.s['dt'], np.asarray(env.record), CHANNELS,
               dict(env.metadata(), ga_source=source,ga_constraints=constraints),
               dict(collection=result, report_camera=view, physics_validated=False,
                    replay_success=accepted)).save(args.output/'trajectory.npz')
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if accepted else 1


if __name__ == '__main__':
    raise SystemExit(main())
