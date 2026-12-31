"""Development-only D200 roll from an already loaded wrap, never from Home.

Run `python3 -m workbench.research.experiments.hug_diameter.loaded_roll
/out/plans/tight200 /out/load200 --probe /out/probe200/probe.json`.
Use the sibling catalog200 static screen to add five interior positions.
The optional probe restricts selection to placements that survived an earlier
reset test. All lanes repeat reverse admission before moving. After placing
the joints and object once, only normal PD commands are issued for 20 s.

Roll retention is a feasibility diagnostic. It cannot qualify an approach,
a demonstration, a policy, or a held-out point. Ticks start at one. Retreat
measures decreasing world X (solver Y) relative to the settled position.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from ..hug_c.control import action_rates, command_bounds
from ..hug_pipeline.contracts import load_study, make_case, save, sha
from ..hug_reverse_ga import criteria, physics


INTERIOR = ((.3, .3, .4), (.7, .15, .15), (.15, .7, .15), (.15, .15, .7), (.5, .1, .4))
GRID = tuple(product((-8, -3, 0, 3, 8), (0, -3, -6, -10), (2, 5, 11)))
DT = .01
SETTLE, PRELOAD, TOTAL = 100, 50, 2000


def _read(path):
    return json.loads(path.read_text())


def _screen(root, study):
    manifest = _read(root/'manifest.json')
    stage = manifest['stages']['catalog-screen']
    file = root/'stages/catalog-screen'/f"attempt-{stage['attempt']:03d}"/'report.json'
    screen = _read(file)
    if (manifest['plan_sha256'] != sha(root/'plan.json') or stage['status'] != 'complete'
            or sha(file) != stage['artifacts']['report.json'] or screen['diameter_mm'] != 200
            or screen['simulation_context'] != study['shared_context']):
        raise ValueError('Changed screen or fixture')
    return [r for r in screen['results'] if r['static_ready']], sha(file)


def _identity(r):
    return tuple(r['q_deg']), tuple(r['xy_mm']), r['feature'], r['root']


def design(root, probe=None):
    study = load_study(root)
    if not study['d100_physics'] or study['diameter_mm'] != 200:
        raise ValueError('Expected D200 fixed-body experiment')
    vertices, tight_sha = _screen(root, study)
    pool, catalog_sha = _screen(root.parent/'catalog200', study)
    anchors = _read(root/'selection.json')['cases'][:3]
    if (len(anchors) != 3 or any(r['split'] != 'train' for r in anchors)
            or {_identity(r) for r in vertices} != {_identity(r) for r in anchors}):
        raise ValueError('Expected three static-ready training anchors')
    if probe:
        data = _read(probe)
        if data['diameter_mm'] != 200:
            raise ValueError('Wrong probe diameter')
        passed = {_identity(r) for r in data['rows'] if len(r['restored']) >= 21
                  and all(x['admitted'] for x in r['restored'])}
        pool = [r for r in pool if _identity(r) in passed]
        if not all(_identity(r) in passed for r in vertices):
            raise ValueError('Anchor failed reset probe')
    triangle = np.array([r['q_deg']+[1.] for r in anchors])
    weights = np.array([r['q_deg']+[1.] for r in pool]) @ np.linalg.inv(triangle)
    inside = np.flatnonzero(weights.min(axis=1) > 1e-6)
    chosen = [int(inside[np.argmin(np.linalg.norm(weights[inside]-target, axis=1))])
              for target in INTERIOR]
    if len(set(chosen)) != len(INTERIOR):
        raise ValueError('Insufficient distinct interior contacts')
    cases = [make_case(r, 200., study['home']) for r in anchors+[pool[i] for i in chosen]]
    rows = []
    for point, case in enumerate(cases, 1):
        for setting, (dq3, dq4, duration) in enumerate(GRID):
            rows.append(dict(lane=len(rows), case_id=case['case_id'], point=point, setting=setting,
                             split='development', anchor=point <= 3, q_deg=case['q_deg'],
                             xy_mm=case['xy_mm'], goal_command=case['goal_command'],
                             object_xyz_m=case['object_xyz_m'], delta_q_deg=[dq3, dq4],
                             roll_duration_s=duration))
    sources = dict(plan=sha(root/'plan.json'), tight=tight_sha, catalog=catalog_sha,
                   probe=sha(probe) if probe else None, source=sha(Path(__file__)))
    return study, cases[0], rows, sources


def commands(rows, settings):
    if len(rows) > 512 or settings['dt'] != DT or settings['hold_duration_s'] != 5:
        raise ValueError('Unexpected lane budget, clock or hold')
    goals = np.array([r['goal_command'] for r in rows])
    delta = np.deg2rad([r['delta_q_deg'] for r in rows])/5
    duration = np.array([r['roll_duration_s'] for r in rows])/DT
    t = np.arange(1, TOTAL+1)[:, None]-SETTLE
    path = np.broadcast_to(goals, (TOTAL, *goals.shape)).copy()
    path[:, :, 2:] += np.clip(t/PRELOAD, 0, 1)[..., None]*delta
    path[:, :, 1] *= 1-np.clip((t-PRELOAD)/duration, 0, 1)
    low, high = command_bounds(settings)
    if (not np.isfinite(path).all() or np.any(path < low-1e-7) or np.any(path > high+1e-7)
            or np.any(np.abs(np.diff(path, axis=0)) > action_rates(settings)/settings['action_ticks']+1e-7)
            or np.any(path[:, :, 0] != 0) or np.any(path[-500:, :, 1] != 0)):
        raise ValueError('Invalid loaded roll command')
    return path


class Admission:
    """Same 1 s settling, permanent violations and final 0.2 s as reverse GA."""
    def __init__(self, rows, settings):
        self.goals = np.array([r['goal_command'] for r in rows])
        self.origins = np.array([r['object_xyz_m'] for r in rows])
        self.bounds = command_bounds(settings)
        self.rate = action_rates(settings)/settings['action_ticks']
        self.violations = np.zeros((len(rows), len(criteria.REASONS)), bool)
        self.good = np.zeros(len(rows), int)
        self.peak = np.zeros(len(rows))

    def update(self, s):
        # violations takes a single origin. Subtract each nominal origin first.
        relative = dict(s, object_pos=s['object_pos']-self.origins)
        mask, xy, _ = criteria.violations(relative, self.goals, self.goals, *self.bounds,
                                          self.rate, np.zeros(3))
        self.violations |= mask
        self.peak = np.maximum(self.peak, xy)
        good = criteria.admission_good(s, self.goals) & ~self.violations.any(1)
        self.good = np.where(good, self.good+1, 0)


def _first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0])+1 if len(hits) else None


def summarize(rows, admission, tape, names):
    """Freeze at the first fault, tracking loss or confirmed hold."""
    for i, row in enumerate(rows):
        s = {k: v[:, i] for k, v in tape.items()}
        admitted = bool(admission.good[i] >= 20 and not admission.violations[i].any())
        contact = s['a'] >= 0
        hard = contact | (s['fault'] > 0) | (s['joint'] > 0)
        held = s['held'] > 0
        finish = _first(hard | held | (s['tracking'] > 0)) or TOTAL
        k = finish-1
        reason = ('admission_failed' if not admitted else 'physical_fault' if hard[k] else
                  'retained' if held[k] else 'tracking_error' if s['tracking'][k] else 'timeout')
        both = (s['prox'] > 0) & (s['dist'] > 0) & (s['wrong'] == 0)
        end = min(finish, SETTLE+PRELOAD+round(row['roll_duration_s']/DT))
        roll = both[SETTLE+PRELOAD:end]
        dx = 1000*(s['x']-s['x'][SETTLE-1])
        row.update(admitted=admitted, good_ticks=int(admission.good[i]),
                   admission_peak_xy_mm=float(admission.peak[i]*1000),
                   violations=[r for r, bad in zip(criteria.REASONS, admission.violations[i]) if bad],
                   reason=reason, retained=reason == 'retained', tick=finish,
                   fault_links=[names[int(s[key][k])] for key in ('a', 'b')] if contact[k] else None,
                   joint_fault=bool(s['joint'][k]), hug_fault=bool(s['fault'][k]),
                   first_wrong_tick=_first(s['wrong'][:finish] > 0),
                   first_contact_loss_tick=_first((~both[:finish]) & (np.arange(finish) >= SETTLE)),
                   first_clear_tick=_first((s['gap'][:finish] >= .02) & (s['floor'][:finish] == 0)),
                   roll_contact_fraction=float(roll.mean()) if len(roll) else None,
                   roll_deg=float(np.rad2deg(s['roll'][k])),
                   max_clearance_mm=float(s['gap'][:finish].max()*1000),
                   clearance_mm=float(s['gap'][k]*1000), best_hold_s=float(s['count'][:finish].max()*DT),
                   hold_s=float(s['count'][k]*DT), contact_fraction=float(s['fraction'][k]),
                   slip_mm=float(s['slip'][k]*1000),
                   settled_delta_x_mm=float(1000*(s['x'][SETTLE-1]-row['object_xyz_m'][0])) if finish >= SETTLE else None,
                   preload_delta_x_mm=float(dx[SETTLE+PRELOAD-1]) if finish >= SETTLE+PRELOAD else None,
                   peak_retreat_mm=float(-dx[SETTLE-1:finish].min()) if finish >= SETTLE else None,
                   delta_x_mm=float(dx[k]) if finish >= SETTLE else None)
    return dict(reasons=dict(Counter(r['reason'] for r in rows)),
                admitted=sum(r['admitted'] for r in rows), retained=sum(r['retained'] for r in rows),
                forbidden_pairs=dict(Counter(' / '.join(sorted(r['fault_links'])) for r in rows
                                             if r['admitted'] and r['fault_links'])))


def measure(env, path, origins, admission):
    import torch
    from elesim_protocol.hug_linear import END_TOLERANCE_M
    from elesim_sim.simulation.contact_metrics import arm_contact_fault_mask
    from elesim_sim.simulation.grasp_metrics import HoldTracker
    from ..mobile_manipulation.d100_offsets import joint_checks

    robot = env.scene.robot
    goals = path[0]
    # Set pose once before advancing time. Preserve the original commanded
    # linear position and let gravity, friction and the actuators do the work.
    env.origin = origins
    env.scene.object.set_pos(origins)
    env.mapper.waypoint[:] = goals
    targets = env.mapper.joint_targets()
    robot.set_dofs_position(targets, dofs_idx_local=env.dofs, zero_velocity=True)
    robot.control_dofs_position(targets, dofs_idx_local=env.dofs)
    # Sim treats every remaining robot link as protected, including the plate.
    roles = env.fault_roles.clone()
    roles[env.robot_link_ids] = torch.where(roles[env.robot_link_ids] == 0, 3, roles[env.robot_link_ids])
    limits = torch.tensor([.008, .12, .12, .12], device=env.device)
    hold = HoldTracker(env.num_envs, env.s, torch, env.device)
    tape = {}
    for k, command in enumerate(path):
        env.tick(command)
        if k < SETTLE:
            admission.update(physics.sample(env))
        raw = robot.get_contacts(exclude_self_contact=False, is_padded=True)
        actual, _, flags = joint_checks(robot.get_dofs_position(dofs_idx_local=env.dofs))
        joint = flags.any(1)
        a = b = torch.full_like(env.ticks, -1)
        if raw['valid_mask'].shape[-1]:
            mask = arm_contact_fault_mask(raw, roles, env.contact_objects, env.assembly_pairs, xp=torch)
            first = mask.long().argmax(1, keepdim=True)
            a, b = [torch.where(mask.any(1), raw[key].gather(1, first).squeeze(1), -1)
                    for key in ('link_a', 'link_b')]
        fault = env.fault | joint | (a >= 0)
        gap = env.object_clearance()
        invalid = env.last_wrong_face | (actual[:, 0].abs() > END_TOLERANCE_M)
        held = hold.update(gap, env.last_floor, env.last_touch, actual, fault, env.relative_object(), invalid)
        frame = dict(a=a, b=b, joint=joint, fault=env.fault, tracking=((actual-command).abs() > limits).any(1),
                     prox=env.last_touch[:, 0], dist=env.last_touch[:, 1], wrong=env.last_wrong_face,
                     gap=gap, floor=env.last_floor, roll=actual[:, 1], x=env.scene.object.get_pos()[:, 0],
                     held=held & (env.grasp_tick >= 0), count=hold.count,
                     fraction=hold.fraction(), slip=hold.maximum_slip)
        for key, value in frame.items():
            if k == 0:
                tape[key] = value.new_empty((len(path), env.num_envs))
            tape[key][k] = value
        if (k+1) % 200 == 0:
            print('loaded roll', k+1, 'of', len(path), flush=True)
    return {k: v.detach().cpu().numpy() for k, v in tape.items()}


def run(root, output, probe=None):
    import torch
    from ..hug_c.environment import HugEnv
    from ..hug_c.experiment import check_versions

    check_versions()
    study, case, rows, sources = design(root, probe)
    settings = study['settings']
    path = commands(rows, settings)
    admission = Admission(rows, settings)
    output.mkdir(parents=True, exist_ok=False)
    exp = dict(settings=settings, simulation_context=study['shared_context'], cases=[case])
    env = HugEnv(exp, case, output/'assets', n_envs=len(rows), backend=study['backend'], auto_reset=False)
    with torch.no_grad():
        tape = measure(env, torch.as_tensor(path, device=env.device, dtype=torch.float32),
                       torch.as_tensor(admission.origins, device=env.device, dtype=torch.float32), admission)
    summary = summarize(rows, admission, tape, env.scene.links.name_by_index)
    save(output/'roll.json', dict(schema='hug-diameter-loaded-roll-v1', diameter_mm=200.,
         diagnostic_only=True, from_home=False, dt_s=DT, settle_ticks=SETTLE, preload_ticks=PRELOAD,
         episode_ticks=TOTAL, world_x='forward, solver Y', sources=sources,
         simulation_context=study['shared_context'], summary=summary, rows=rows))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--probe', type=Path)
    run(**vars(parser.parse_args()))
