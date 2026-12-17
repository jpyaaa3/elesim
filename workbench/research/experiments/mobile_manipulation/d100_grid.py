"""Prepare Pilot commands locally, replay the batch in the installed Sim environment."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np


@dataclass(frozen=True)
class Cylinder:
    """One homogeneous cylinder per scene. Only its diameter varies in this study."""
    diameter_mm: float = 100.
    height_m = 1.1
    mass_kg = .3

    def __post_init__(self):
        if not np.isfinite(self.diameter_mm) or self.diameter_mm <= 0:
            raise ValueError('Expected a finite positive diameter in mm')

    @property
    def radius_m(self):
        return self.diameter_mm / 2000.

    @property
    def density(self):
        return self.mass_kg / (np.pi*self.radius_m**2*self.height_m)

    @property
    def inertia_kg_m2(self):
        """Analytic principal moments about the centre, local Z along the axis."""
        transverse = self.mass_kg * (3*self.radius_m**2 + self.height_m**2) / 12
        return [transverse, transverse, self.mass_kg*self.radius_m**2 / 2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid(model, divisions):
    """Keep every contact root, with the mapper minimum-mu choice first."""
    candidates = model.sample_triangle(divisions)
    solved = model.solve_many([row['xy_mm'] for row in candidates])
    groups = {}
    for row, result in zip(candidates, solved):
        if result is None or not np.allclose(result['q_deg'], row['q_deg'], atol=1e-6, rtol=0):
            raise ValueError(f"Pilot inverse mismatch at {row}")
        index = np.rint(np.array(result['weights']) * divisions).astype(int)
        weights = index / divisions
        if index.sum() != divisions or not np.allclose(result['weights'], weights, atol=1e-8, rtol=0):
            raise ValueError('Inverse left the requested grid')
        groups.setdefault(tuple(index), []).append(dict(row, weights=weights.tolist()))
    if len(groups) != (divisions + 1) * (divisions + 2) // 2:
        raise ValueError('Grid includes unsupported poses, report missing poses before replay')
    rows = []
    for number, key in enumerate(sorted(groups), 1):
        for rank, row in enumerate(sorted(groups[key], key=lambda r: r['mu_min'])):
            rows.append(dict(row, point=number, rank=rank))
    return rows


def prepare(root, output, divisions):
    from elesim_pilot.reconstruction.hug import HugModel
    model = HugModel(root)
    rows = grid(model, divisions)
    commands = np.stack([model.commands(row) for row in rows])
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'commands.npy', commands)
    spec = dict(cases=rows, divisions=divisions, policy=model.meta,
                commands_sha256=digest(output / 'commands.npy'))
    (output / 'cases.json').write_text(json.dumps(spec, indent=2))
    print(len(rows), 'placements', commands.shape)


class Lane:
    """Present one environment's raw link/contact data to Sim's scalar evaluator."""
    def __init__(self, entity):
        self.links = entity.links

    def get_links_pos(self):
        return self.positions

    def get_links_quat(self):
        return self.quats

    def get_contacts(self, **kwargs):
        return self.contacts

    def get_pos(self):
        return self.pos

    def get_quat(self):
        return self.quat


def contacts(entity):
    raw = entity.get_contacts(exclude_self_contact=False, is_padded=True)
    fields = ('link_a', 'link_b', 'position', 'normal', 'force_a', 'valid_mask', 'penetration')
    return {key: raw[key].detach().cpu().numpy() for key in fields if key in raw}


def summarize(root):
    """Keep the test denominator independent of the observed outcome."""
    spec = json.loads((root / 'cases.json').read_text())
    with (root / 'run.log').open() as log:
        results, = [json.loads(line[7:]) for line in log if line.startswith('RESULT ')]
    records = []
    for case, result in zip(spec['cases'], results, strict=True):
        if any(result[k] != value for k, value in case.items()):
            raise ValueError('Unexpected placement or order')
        e = result['evaluation']
        if (result['reason'] == 'success') != e['success']:
            raise ValueError('Inconsistent physical verdict')
        records.append(dict(point=case['point'], rank=case['rank'], root=case['root'],
                            q3_deg=case['q_deg'][0], q4_deg=case['q_deg'][1],
                            x_mm=case['xy_mm'][0], y_mm=case['xy_mm'][1], mu_min=case['mu_min'],
                            **dict(zip(('wA', 'wB', 'wC'), case['weights'])),
                            result=result['reason'], grasp=int(result['grasp']), tick=result['tick'],
                            best_hold_s=result['best_hold_s'], hold_s=e['hold_s'],
                            slip_mm=1000*e['slip_m'], clearance_mm=1000*e['clearance_m'],
                            contact_fraction=e['contact_fraction'],
                            placement_error_mm=1000*result['placement_error_m']))
    (root / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    with (root / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for rank in sorted({r['rank'] for r in records}):
        subset = [r for r in records if r['rank'] == rank]
        print('rank', rank, 'success', sum(r['result'] == 'success' for r in subset), '/', len(subset))


def replay(root, urdf, *, offsets=False, free=False, select=None, trace=None):
    spec = json.loads((root / 'cases.json').read_text())
    if digest(root / 'commands.npy') != spec['commands_sha256'] or spec['policy']['diameter_mm'] != 100:
        raise ValueError('Wrong D100 command batch')
    cmd = np.load(root / 'commands.npy', allow_pickle=False)
    if offsets and select is None:
        if __package__:
            from .d100_offsets import placements as select
        else:
            from d100_offsets import placements as select
    return replay_cases(urdf, spec['policy'], spec['cases'], cmd, free=free, trace=trace,
                        select=select if offsets else None, planted=(root / 'planted').exists())


def replay_cases(urdf, policy, rows, cmd, *, cylinder=Cylinder(), free=False, trace=None,
                 select=None, planted=False, diagnostics=None):
    """Share one scene and servo setup across scalar, offset and diameter runs."""
    import genesis as gs
    import torch
    from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
    from elesim_sim.robot.arm.actuation import configure_position_gains, PositionGains
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation
    from elesim_sim.simulation.materials import apply_link_friction
    from elesim_sim.simulation.model_frames import neutral_frame

    cfg = policy['required_physics']
    if digest(urdf) != cfg['model_sha256'] or gs.__version__ != cfg['genesis_version']:
        raise ValueError('Wrong assembly or Genesis version')
    n = len(rows)
    dt = cfg['dt_s']
    if (cmd.shape != (n, round(policy['episode_s']/dt)+1, 4)
            or not np.isfinite(cmd).all() or not np.allclose(cmd[:, 0], policy['home'])
            or np.any(abs(np.diff(cmd, axis=1)) > np.array(cfg['command_slew_per_s'])*dt+1e-7)):
        raise ValueError('Invalid command batch')
    if select is not None:
        rows, source = select(rows)
        n = len(rows)
    batch = select is not None or diagnostics is not None
    gs.init(backend=gs.gpu, logging_level='warning', seed=71)
    print('GPU', torch.cuda.get_device_properties(0), flush=True)
    rigid = dict(cfg['rigid_options'])
    rigid['constraint_solver'] = gs.constraint_solver.Newton
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt, substeps=cfg['substeps']),
                     rigid_options=gs.options.RigidOptions(**rigid), show_viewer=False)
    floor = scene.add_entity(gs.morphs.Plane())
    robot = scene.add_entity(gs.morphs.URDF(file=str(urdf), fixed=not free, pos=(0., 0., .32),
                             merge_fixed_links=False, visualization=False, **cfg['urdf_options']))
    half_height = cylinder.height_m / 2
    obj = scene.add_entity(gs.morphs.Cylinder(radius=cylinder.radius_m, height=cylinder.height_m,
                           pos=(2., 2., half_height), fixed=False),
                           material=gs.materials.Rigid(rho=cylinder.density, friction=cfg['friction']['floor']))
    scene.build(n_envs=n, env_spacing=(3., 3.), center_envs_at_origin=False)
    if diagnostics is not None:
        diagnostics.verify_object(obj, cylinder)
    floor.set_friction(cfg['friction']['floor'])
    apply_link_friction(robot, arm=cfg['friction']['arm'], feet=cfg['friction']['feet'])
    node = neutral_frame(urdf, 'node0')
    places = []
    for row in rows:
        x, y = row.get('actual_xy_mm', row['xy_mm'])
        pt = node @ [(y-policy['solver_origin_offset_mm'])/1000, -x/1000, 0., 1.]
        places.append([*pt[:2], half_height])

    def tensor(x):
        return torch.as_tensor(x, device=gs.device, dtype=gs.tc_float).contiguous()

    def indices(names):
        return [int(np.asarray(robot.get_joint(name).dofs_idx_local).item()) for name in names]

    legs = indices(GO2_STAND_Q)
    stand = tensor(np.tile(list(GO2_STAND_Q.values()), (n, 1)))
    robot.set_dofs_position(stand, dofs_idx_local=legs)
    robot.set_dofs_kp(np.full(len(legs), 90.), dofs_idx_local=legs)
    robot.set_dofs_kv(np.full(len(legs), 6.), dofs_idx_local=legs)
    robot.control_dofs_position(stand, dofs_idx_local=legs)
    if batch:
        evaluators = [HoldEvaluation()]  # Only supplies contact roles and arm topology.
    else:
        evaluators = [HoldEvaluation() if cylinder == Cylinder() else
                      HoldEvaluation(radius_m=cylinder.radius_m, height_m=cylinder.height_m) for _ in rows]
    arm, object_lane = Lane(robot), Lane(obj)
    for i, ev in enumerate(evaluators):
        ev.reset(str(i))
        ev._prepare_topology(arm, object_lane)
    names = evaluators[0].joint_names
    dofs = indices(names + ('j_gripper_base_claw_left', 'j_gripper_base_claw_right'))
    configure_position_gains(robot, dofs, [dofs[0], *dofs[-2:]], PositionGains(**cfg['gains']))
    targets = np.zeros((len(cmd[0]), len(cmd), 14))
    targets[:, :, :12] = cmd.transpose(1, 0, 2)[:, :, [0, 1]+[2]*5+[3]*5]
    targets = tensor(targets)
    if select is not None:
        gather = torch.as_tensor(source, device=gs.device)
        targets = targets.index_select(1, gather)
    robot.set_dofs_position(targets[0], dofs_idx_local=dofs)
    monitor = None
    if free:
        if __package__:
            from .d100_body import settle, PlantedReplay
        else:
            from d100_body import settle, PlantedReplay
        monitor, places = settle(scene, robot, obj, dofs, targets[0], node, rows,
                                 policy['solver_origin_offset_mm'], tensor, half_height=half_height)
    obj.set_pos(tensor(places))
    obj.zero_all_dofs_velocity()
    errors = np.linalg.norm(obj.get_pos().cpu().numpy()-places, axis=1)
    if errors.max() > 1e-6:
        raise ValueError('Object placement failed')
    if batch:
        if __package__:
            from .d100_offsets import evaluate
        else:
            from d100_offsets import evaluate
        stance = None
        if free and planted:
            stance = PlantedReplay(robot, urdf, legs, monitor)
        if diagnostics is not None:
            diagnostics.start(robot, places, targets.device, evaluators[0])
        return evaluate(scene, robot, obj, floor, dofs, targets, rows, errors, urdf, evaluators[0],
                        monitor, trace, stance, cylinder=cylinder, diagnostics=diagnostics)
    results = [None]*n
    best_hold = np.zeros(n)
    active = set(range(n))
    start = time.monotonic()
    print('ready', n, 'max placement error (m)', errors.max(), flush=True)
    for k, target in enumerate(targets):
        robot.control_dofs_position(target, dofs_idx_local=dofs)
        scene.step()
        joints = robot.get_dofs_position(dofs_idx_local=dofs[:12]).cpu().numpy()
        measured = np.column_stack((joints[:, :2], joints[:, 2:7].mean(1), joints[:, 7:].mean(1)))
        positions, quats = robot.get_links_pos().cpu().numpy(), robot.get_links_quat().cpu().numpy()
        xyz, quat = obj.get_pos().cpu().numpy(), obj.get_quat().cpu().numpy()
        rc, oc = contacts(robot), contacts(obj)
        for i in tuple(active):
            arm.positions, arm.quats = positions[i], quats[i]
            object_lane.pos, object_lane.quat = xyz[i], quat[i]
            arm.contacts = {key: a[i] for key, a in rc.items()}
            object_lane.contacts = {key: a[i] for key, a in oc.items()}
            ev = evaluators[i]
            result = ev.sample(arm, object_lane, measured[i], cmd[i,k], dt, dict(zip(names, joints[i])))
            best_hold[i] = max(best_hold[i], result['hold_s'])
            reason = None
            if result['physical_fault']:
                reason = 'physical_fault'
            elif result['success']:
                reason = 'success'
            elif k == len(targets)-1:
                reason = 'timeout'
            elif np.any(abs(measured[i]-cmd[i,k]) > [.008,.12,.12,.12]):
                reason = 'tracking_error'
            if reason:
                results[i] = dict(rows[i], reason=reason, tick=k, grasp=bool(ev.grasp),
                                  best_hold_s=best_hold[i], evaluation=result, xyz_m=places[i],
                                  placement_error_m=errors[i], actual=measured[i].tolist())
                active.remove(i)
        if k % 100 == 0 or not active:
            print(k, 'remaining', len(active), 'elapsed', round(time.monotonic()-start, 2), flush=True)
        if not active:
            break
    print('RESULT', json.dumps(results, default=lambda x: x.item(), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'replay', 'summarize', 'offsets', 'free'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--policy', type=Path, default=Path('payload/data/policies/hug-d100'))
    parser.add_argument('--urdf', type=Path, default=Path('/opt/elesim/data/models/assemblies/zed-mini/robot.physics.urdf'))
    parser.add_argument('--divisions', type=int, default=8)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.policy, args.directory, args.divisions)
    elif args.mode == 'summarize':
        summarize(args.directory)
    else:
        replay(args.directory, args.urdf, offsets=args.mode in ('offsets','free'), free=args.mode == 'free')
