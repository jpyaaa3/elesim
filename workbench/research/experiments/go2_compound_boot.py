"""Independent Go2 servo start and contact calibration for single-scene trials.

No Genesis, torch or Sim imports until a physical experiment requests them.
Use in a separate process: the solver guard intentionally lasts until exit.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


FEET = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')


def _array(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def set_foot_friction(robot, nominal, scale=1.):
    """Set only foot material, verify each simulation geometry, return FL FR RL RR."""
    mu = float(nominal) * float(scale)
    if not .01 <= mu <= 5:
        raise ValueError(f'Invalid foot friction {mu}')
    feet = [robot.get_link(name) for name in FEET]
    for foot in feet:
        foot.set_friction(mu)
    return read_foot_friction(robot,mu)


def read_foot_friction(robot,expected):
    """Verify contacts after preparation without writing or masking a reset."""
    values = []
    for name,mu in zip(FEET,np.broadcast_to(expected,(len(FEET),))):
        foot = robot.get_link(name)
        if not foot.geoms:
            raise RuntimeError(f'{foot.name} has no contact geometry')
        coefficients = [float(_array(g.get_friction()).item()) for g in foot.geoms]
        np.testing.assert_allclose(coefficients, mu, rtol=1e-6, atol=1e-7, err_msg=foot.name)
        values.append(coefficients[0])
    return np.array(values)


def _tripwire(cls, name, attempts):
    """Fail inside the attempted constructor or dispatch, including imported aliases."""
    if not hasattr(cls, name):
        raise RuntimeError(f'Solver audit requires {cls.__name__}.{name}')

    def forbidden(*args, **kwargs):
        event = f'{cls.__name__}.{name}'
        attempts.append(event)
        print('SOLVER_VIOLATION', event, flush=True)
        raise RuntimeError(f'Independent boot attempted {event}')

    setattr(cls, name, forbidden)


def _ban_prediction():
    from elesim_sim.robot.go2.pympc_solver import PyMpcForceSolver
    from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver
    attempts = []
    for cls, methods in (
        (PyMpcForceSolver, ('__init__', 'solve', 'dispatch_measured', 'prepare_prediction')),
        (JaxMppiSolver, ('__init__', 'compute_control', 'dispatch_control')),
    ):
        for method in methods:
            _tripwire(cls, method, attempts)
    print('BOOT_GUARD', 'PyMpcForceSolver JaxMppiSolver constructors and dispatch blocked', flush=True)
    return attempts


@dataclass(frozen=True)
class ServoSettings:
    physical_friction: float
    joint_armature: float
    joint_damping: float
    joint_frictionloss: float
    stand_kp: float
    stand_kv: float

    @classmethod
    def from_config(cls, config):
        return cls(config.mpc_physical_friction, config.mpc_joint_armature,
                   config.mpc_joint_damping, config.mpc_joint_frictionloss,
                   config.leg_kp, config.leg_kv)


class IndependentStand:
    """Minimal position servo matching the common reset protocol; cannot walk."""
    _walking_recovery = False
    _brake_step = None
    fault_reason = ''

    def __init__(self, robot, indices, target, settings, attempts):
        self.robot = robot
        self._leg_dof_idxs = list(indices)
        self.target = np.array(target, dtype=float)
        self._config = settings
        self.attempts = attempts
        self.reset_locomotion()

    @property
    def _controller(self):
        return self

    @property
    def locomotion_stage(self):
        # A servo command mode, not an acceptance gate. Check the measured pose separately.
        return 'stand' if self.ticks >= 180 else 'preparing'

    def reset_locomotion(self):
        self.ticks = 0
        self.robot.set_dofs_kp(np.full(12, self._config.stand_kp), dofs_idx_local=self._leg_dof_idxs)
        self.robot.set_dofs_kv(np.full(12, self._config.stand_kv), dofs_idx_local=self._leg_dof_idxs)

    def _apply_physics_params(self):
        set_foot_friction(self.robot, self._config.physical_friction)
        for stem in ('armature', 'damping', 'frictionloss'):
            expected = np.full(12, getattr(self._config, 'joint_' + stem))
            getattr(self.robot, 'set_dofs_' + stem)(expected, dofs_idx_local=self._leg_dof_idxs)
            actual = getattr(self.robot, 'get_dofs_' + stem)(dofs_idx_local=self._leg_dof_idxs)
            np.testing.assert_allclose(_array(actual).reshape(12), expected, atol=1e-7)

    def set_arm_q_for_metrics(self, target):
        self.arm_q = tuple(target)

    def set_planar_velocity(self, *cmd):
        if len(cmd) != 3 or any(cmd):
            raise RuntimeError('Independent stand accepts only zero velocity')

    def step(self):
        if self.attempts:
            raise RuntimeError(f'Solver guard triggered: {self.attempts}')
        self.robot.control_dofs_position(self.target, dofs_idx_local=self._leg_dof_idxs)
        self.ticks += 1

    def capture_physics_contacts(self):
        # CTS captures actual floor contacts with HomeGait.capture_loads after preparation.
        pass


def build_independent(ab, cfg, seed=71):
    """Return the usual research resource tuple without constructing Go2Locomotion."""
    attempts = _ban_prediction()
    urdf = ab.MODEL / 'robot.physics.urdf'
    if sha256(urdf.read_bytes()).hexdigest() != ab.URDF_HASH:
        raise ValueError('Unexpected Go2 URDF')
    ab.gs.init(backend=ab.gs.gpu, logging_level='warning', seed=seed)
    scene, robot, legs, names, arms = ab.build_plant(urdf)
    ab.torch.set_num_threads(1)
    ab.torch.set_grad_enabled(False)
    # build_plant returns joint-major indices; servo and Genesis leg writes are leg-major.
    initial = np.asarray(ab.REF, dtype=float)
    indices = np.asarray(legs)[ab.LEG_ORDER].tolist()
    stand = IndependentStand(robot, indices, initial[ab.LEG_ORDER],
                             ServoSettings.from_config(cfg.go2_locomotion_config), attempts)
    robot.set_dofs_position(initial, dofs_idx_local=legs)
    stand._apply_physics_params()
    print('BOOT_READY', ab.URDF_HASH, 'legs', indices, 'guard_attempts', attempts, flush=True)
    return scene, robot, legs, names, arms, stand, initial.copy()


def _forces(robot, floor, feet):
    contacts = robot.get_contacts(with_entity=floor, is_padded=True)
    valid = _array(contacts['valid_mask']).reshape(-1).astype(bool)
    a = _array(contacts['link_a']).reshape(-1)[valid]
    b = _array(contacts['link_b']).reshape(-1)[valid]
    force = _array(contacts['force_a']).reshape(-1, 3)[valid]
    return np.stack([force[a == link.idx].sum(0) - force[b == link.idx].sum(0) for link in feet])


def check_response(scales, forces):
    """Compare tangential reactions under identical forces against nominal repeat error."""
    forces = np.asarray(forces, dtype=float)
    if (forces.ndim != 4 or forces.shape[-2:] != (4, 3) or forces.shape[0] != len(scales)
            or not np.isfinite(forces).all() or list(scales[:2]) != [1., 1.]):
        raise ValueError('Expected two nominal runs followed by scaled runs, Tx4x3 per run')
    # Ignore samples where a foot ceased to carry weight in any test.
    valid = (np.abs(forces[..., 2]) > 5).all(axis=0)
    if not np.any(valid):
        raise ValueError('No common loaded contact samples')
    delta = np.sqrt(np.mean((forces[:, :, :, 0][:, valid] - forces[0, :, :, 0][valid])**2, axis=1))
    floor_noise = max(1e-4, 3*float(delta[1]))
    return dict(scales=list(scales), common_loaded_samples=int(valid.sum()),
                rms_fx_delta_n=delta.tolist(), threshold_n=floor_noise,
                effective=(delta[2:] > floor_noise).tolist())


def friction_probe(ab, cfg, out):
    """Separate same-state terminal foot-load ramps, no walking policy or tuned commands."""
    from elesim_sim.runtime import SimMover

    resources = build_independent(ab, cfg)
    scene, robot, _, _, _, servo, _ = resources
    foot_links = [robot.get_link(name) for name in FEET]
    torch = ab.torch
    device = robot.get_pos().device
    ids = torch.tensor([int(link.idx) for link in foot_links], device=device, dtype=torch.int32)
    local = [link.idx_local for link in foot_links]
    # Opposed ramp pairs give zero net horizontal force and nominally zero yaw.
    schedule = np.repeat(np.arange(0., 81., 5.), 2)
    applied = np.zeros((len(schedule), 4, 3))
    applied[:, :, 0] = schedule[:, None] * [1., 1., -1., -1.]
    applied_gpu = torch.as_tensor(applied, device=device, dtype=torch.float32)
    home = ab.POSES['home']
    scales = (1., 1., .93, .95, .97, .98, 1.02, 1.03, 1.05, 1.07)
    forces, positions, initial, actual = [], [], [], []
    for scale in scales:
        ab.reset_case(*resources, home)
        mover = SimMover(robot, cfg.sim_param, cfg.joint_limit, 10, 5,
                         linear_joint_name='j_plate_housing', roll_joint_name='j_housing_wedge',
                         bend_joint_names=['j_wedge_node0'] + [f'j_node{i}_node{i+1}' for i in range(9)],
                         control_mode='ideal', mapping_cfg=cfg.mapping_config)
        mover.set_4dof_instant(*home)
        for _ in range(180):
            mover.control_4dof(*home)
            servo.step()
            scene.step()
        base = _forces(robot, ab.trial_floor, foot_links)
        if np.any(np.abs(base[:, 2]) <= 5):
            raise RuntimeError('Foot contact not established before calibration')
        initial.append(np.r_[ab.array(robot.get_qpos()), ab.array(robot.get_dofs_velocity()), base.ravel()])
        actual.append(set_foot_friction(robot, servo._config.physical_friction, scale))
        reaction, xyz = [], []
        for wrench in applied_gpu:
            mover.control_4dof(*home)
            servo.step()
            scene.sim.rigid_solver.apply_links_external_wrench(force=wrench, links_idx=ids, local=False)
            scene.step()
            reaction.append(_forces(robot, ab.trial_floor, foot_links))
            xyz.append(_array(robot.get_links_pos(links_idx_local=local)).reshape(4, 3).copy())
        forces.append(reaction)
        positions.append(xyz)
        print('PROBE', scale, actual[-1], 'baseline_N', np.abs(base[:, 2]), flush=True)
    report = check_response(scales, forces)
    errors = np.max(np.abs(np.array(initial)-initial[0]), axis=1)
    report.update(initial_max_delta=errors.tolist(), matched_start=bool(errors.max() <= max(1e-5, 3*errors[1])),
                  guard_attempts=servo.attempts, coef=np.asarray(actual).tolist())
    folder = Path(out) / 'calibration'
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'friction.npz', scales=scales, initial=initial, coefficients=actual,
                        forces=forces, xyz=positions, applied=applied)
    (folder / 'friction.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print('PROBE_RESULT', json.dumps(report), flush=True)
    return report
