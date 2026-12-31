"""Measure stability after restoring a loaded grasp, before spending any PPO."""
import argparse
import json
from pathlib import Path
import numpy as np

from ..hug_pipeline.contracts import load_study, make_case, save
from ..hug_reverse_ga.criteria import admission_good, error, tilt
from ..hug_reverse_ga.physics import restore_leg_hold, sample


def describe(s, goals, i):
    return dict(admitted=bool(admission_good(s, goals)[i] and not s['fault'][i] and not s['wrong'][i]),
                touch=s['touch'][i].tolist(), floor=bool(s['floor'][i]),
                translational_speed_mm_s=float(np.linalg.norm(s['object_vel'][i])*1000),
                angular_speed_deg_s=float(np.rad2deg(np.linalg.norm(s['object_ang'][i]))),
                pose_error=float(error(s['actual'], goals)[i]),
                tilt_deg=float(np.rad2deg(tilt(s['object_quat']))[i]),
                fault=bool(s['fault'][i]), wrong=bool(s['wrong'][i]))


def probe(root, output, margin, good, steps):
    import torch
    from ..hug_c.environment import HugEnv
    study = load_study(root)
    screen = json.loads((root/'stages/catalog-screen/attempt-001/report.json').read_text())
    if screen['simulation_context'] != study['shared_context']:
        raise ValueError('Changed physics')
    rows = [x for x in screen['results'] if x['static_ready'] and x['preparation_margin_mm'] >= margin
            and x['wrap_good_ticks'] >= good]
    cases = [make_case(r, study['diameter_mm'], study['home']) for r in rows]
    output.mkdir(parents=True, exist_ok=False)
    exp = dict(settings=study['settings'],simulation_context=study['shared_context'],cases=[cases[0]])
    goals = np.asarray([c['goal_command'] for c in cases])
    env = HugEnv(exp, cases[0], output/'assets', n_envs=len(rows), backend=study['backend'], auto_reset=False)
    env.reset()
    env.scene.object.set_pos(torch.as_tensor([c['object_xyz_m'] for c in cases], device=env.device, dtype=torch.float32))
    cmd = torch.as_tensor(goals, device=env.device, dtype=torch.float32)
    env.mapper.waypoint[:] = cmd
    targets = env.mapper.joint_targets()
    env.scene.robot.set_dofs_position(targets,dofs_idx_local=env.dofs,zero_velocity=True)
    env.scene.robot.control_dofs_position(targets,dofs_idx_local=env.dofs)
    for _ in range(round(1 / env.s['dt'])):
        env.tick(cmd)
    baseline = env.scene.scene.get_state()
    for r in rows:
        r['restored'] = []
    for t in range(steps + 1):
        if t == 1:
            env.reset()
            env.scene.scene.reset(baseline)
            restore_leg_hold(env)
            env.mapper.waypoint[:] = cmd
            env.scene.robot.control_dofs_position(env.mapper.joint_targets(),dofs_idx_local=env.dofs)
        if t:
            env.tick(cmd)
        state = sample(env)
        for i,r in enumerate(rows):
            r['restored'].append(describe(state, goals, i))
    save(output/'probe.json', dict(diameter_mm=study['diameter_mm'], margin_mm=margin, good_ticks=good, rows=rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--margin', type=float, default=8.)
    p.add_argument('--good', type=int, default=85)
    p.add_argument('--steps', type=int, default=20)
    args = p.parse_args()
    probe(args.study,args.output,args.margin,args.good,args.steps)
