"""E1 H/P/X, E2, E4 single-plant disturbances and delayed observations.

The sample passed to the independent guard and PD loop is never replaced.
Only observe() returns the four delivered sensor streams. Calibration and
intervention metadata are for the offline auditor, never for the actor.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import go2_compound_domains as legacy
    from .go2_compound_boot import FEET, read_foot_friction, _forces
else:  # GPU worker stages these checked-in modules beside the trial driver.
    import go2_compound_domains as legacy
    from go2_compound_boot import FEET, read_foot_friction, _forces


STREAMS = ('joints', 'loads', 'arm', 'imu')
AXES = {'W': [1., 0.], 'S': [-1., 0.], 'A': [0., 1.], 'D': [0., -1.]}
TENSOR = ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def model_key(case):
    p = case['physical']
    mass, offset = float(p['upper_mass_kg']), np.asarray(p['com_mm'], dtype=float)
    eligible = case['suite'] in ('E2','E4') or (case['suite']=='E1' and case['group'] in ('H','P','X'))
    _require(eligible and 4.5 <= mass <= 4.725 and offset.shape == (2,)
             and np.linalg.norm(offset) <= 7.68, 'invalid E2 assembly')
    return (mass, *map(float, offset))


def _shift_plate(xml, offset):
    """Redistribute mass inside the fixed plate without moving its collisions.

    Keep the second moment about the old plate CoM fixed and shift the first
    moment. The parallel-axis correction gives the new central inertia.
    """
    plate = xml.find("./link[@name='plate']")
    origin = plate.find('inertial/origin')
    _require(np.array_equal(np.fromstring(origin.get('rpy'), sep=' '), np.zeros(3)),
             'unexpected plate principal axes')
    mass = float(plate.find('inertial/mass').get('value'))
    origin.set('xyz', ' '.join(format(v, '.16g') for v in
                               np.fromstring(origin.get('xyz'), sep=' ')+offset))
    inertia = legacy._tensor(plate) - mass*(np.eye(3)*np.dot(offset, offset)-np.outer(offset, offset))
    eig = np.linalg.eigvalsh(inertia)
    _require(eig[0] > 0 and eig[0]+eig[1] >= eig[2], 'invalid shifted inertia')
    element = plate.find('inertial/inertia')
    for attr, value in zip(TENSOR, inertia[np.triu_indices(3)], strict=True):
        element.set(attr, format(value, '.16g'))


def variant(origin, key):
    """Generate both immutable model inputs in memory, preserving all geometry."""
    robot = ET.parse(origin/'robot.physics.urdf')
    arm = ET.parse(origin/'arm.physics.urdf')
    masses, whole = legacy._masses(arm), legacy._masses(robot)
    nominal = sum(masses.values())
    _require(abs(nominal-4.5) < 1e-7 and all(whole[k] == m for k, m in masses.items()),
             'wrong 4.5kg reference')
    mount = robot.find("./joint[@name='j_go2_base_arm_plate']/origin")
    _require(np.array_equal(np.fromstring(mount.get('rpy'), sep=' '), np.zeros(3)),
             'unexpected plate mounting frame')
    mass, x, y = key
    scale = mass/nominal if mass != 4.5 else 1.
    offset = np.array([x, y, 0.])*.001*mass/(masses['plate']*scale)
    for xml in (arm, robot):
        if scale != 1.:
            legacy._update_density(xml, {name: scale for name in masses})
        if offset.any():
            _shift_plate(xml, offset)
    model = dict(key=key, nominal_urdf_kg=sum(whole.values()), nominal_live_kg=legacy.NOMINAL_LIVE_KG,
                 expected_live_kg=legacy.NOMINAL_LIVE_KG + mass - nominal, plate_shift_m=offset.tolist(),
                 source_hash=legacy._hash(origin/'robot.physics.urdf'),
                 source_arm_hash=legacy._hash(origin/'arm.physics.urdf'))
    return robot, arm, model


def prepare_models(ab, plan, output_root):
    """One process owns a single inertial model, including all paired controls."""
    _require(plan and len({model_key(c) for c in plan}) == 1, 'E2 process mixes assembly variants')
    key = model_key(plan[0])
    origin = Path(ab.MODEL).resolve()
    _require(not hasattr(ab, 'robust_model') and not hasattr(ab, 'domain_model') and
             legacy._hash(origin/'robot.physics.urdf') == ab.URDF_HASH, 'unverified plant')
    robot, arm, model = variant(origin, key)
    if key != (4.5, 0., 0.):
        # Scope temporary assets to the run. The source trees are never edited.
        ab.robust_tmp = tempfile.TemporaryDirectory(prefix='e2-model-', dir=output_root)
        dest = Path(ab.robust_tmp.name)
        (dest/'assets').symlink_to(origin/'assets', target_is_directory=True)
        arm.write(dest/'arm.physics.urdf')
        robot.write(dest/'robot.physics.urdf')
        ab.MODEL = dest
        ab.URDF_HASH = legacy._hash(dest/'robot.physics.urdf')
    model.update(robot_hash=ab.URDF_HASH, arm_hash=legacy._hash(ab.MODEL/'arm.physics.urdf'))
    ab.robust_origin = origin
    ab.robust_model = model
    return model


def timestamps(case):
    """Capture indices in joints, loads, arm, IMU order. Tick zero pads startup."""
    length = case['n'] + 221
    schedules = case['physical']['delay_ticks']
    _require(set(schedules) == set(STREAMS), 'sensor channels')
    indices = np.empty((length, 4), dtype=int)
    for i, stream in enumerate(STREAMS):
        events = schedules[stream]
        ticks = [t for t, _ in events]
        allowed = {'E1': (0,1), 'E2': (1,2), 'E4': (0,)}[case['suite']]
        _require(ticks and ticks[0] == 0 and ticks == sorted(set(ticks)) and
                 all(type(t) is int and 0 <= t < length and type(d) is int and d in allowed
                     for t, d in events), 'invalid E2 clock')
        for t, delay in events:
            indices[t:, i] = delay
    return np.maximum(0, np.arange(length)[:, None]-indices)


class DelayedSensors:
    def __init__(self, case):
        self.tick = 0
        self.history = deque(maxlen=3)
        self.indices = timestamps(case)
        self.noise = np.random.default_rng(case['noise_seed']).normal(
            0., case['gyro_sigma'], (len(self.indices), 3))
        self.delay = int(case['physical']['delay_ticks']['joints'][0][1])
        self.capture_tick = 0

    def observe(self, k, sample):
        _require(k == self.tick and k < len(self.indices), 'lost or duplicated sensor tick')
        self.tick += 1
        self.history.append(sample)
        joint, load, _, imu = self.indices[k]
        self.capture_tick = int(joint)
        self.delay = k-self.capture_tick
        proprio = self.history[-1-(k-joint)]
        body = self.history[-1-(k-imu)]
        forces = self.history[-1-(k-load)]
        # Body orientation and gyro use the same IMU clock. Do not return a
        # writable view of the guard's state, even during the initial padding.
        return replace(proprio, q=proprio.q.copy(), dq=proprio.dq.copy(), feet=proprio.feet.copy(),
                       pos=body.pos.copy(), world_velocity=body.world_velocity.copy(),
                       rot=body.rot, omega=body.omega+self.noise[k][None], loads=forces.loads.copy())


class Excitation:
    """Match contact events in raw physics time, before delayed feedback."""
    def __init__(self, case, live_mass=None):
        self.pulse = next((e for e in case['events'] if e['type'] == 'push'), None)
        if case['suite'] == 'E1' and self.pulse is not None:
            _require(self.pulse['acceleration_m_s2'] == .5 and live_mass is not None
                     and np.isfinite(live_mass) and live_mass > 0., 'invalid E1 load')
            self.pulse = dict(self.pulse, impulse_ns=.05*live_mass)
        self.boundary = next((e for e in case['events'] if e['type'] == 'boundary'), None)
        self.start = self.origin = self.last = None
        self.initial = np.asarray(case['physical']['foot_friction'], dtype=float)
        _require(self.initial.shape == (4,) and np.all((self.initial >= .744-1e-12)
                 & (self.initial <= .856+1e-12)), 'invalid foot material')
        self.tick = 0

    def sample(self, k, s):
        _require(k == self.tick, 'unrecorded excitation interval')
        self.tick += 1
        mu = self.initial
        if self.boundary:
            b = self.boundary
            if self.origin is None:
                self.origin = s.pos[0, :2].copy()
                yaw = s.rpy[0, 2]
                self.direction = Rotation.from_euler('z', yaw).apply([*AXES[b['axis']], 0.])[:2]
            along = (s.feet[0, :, :2]-self.origin) @ self.direction
            mu = np.where(along >= b['distance_m'], b['after_friction'], self.initial)
        p, force = self.pulse, None
        if p:
            if self.start is None and k >= p['tick']:
                if p['trigger'] != 'transfer':
                    self.start = k
                elif (k < p['end_search'] and self.last is not None and
                      np.any((self.last <= 5.) & (s.loads[0] > 5.))):
                    self.start = k
            if self.start is not None and k-self.start < p['duration']:
                _require(p['duration'] == 10 and p['frame'] == 'world'
                         and p['reference'] == 'body_com', 'unexpected impulse definition')
                force = np.zeros(3)
                sign, axis = p['axis']
                force['xy'.index(axis)] = (1 if sign == '+' else -1)*p['impulse_ns']/.10
        self.last = s.loads[0].copy()
        return mu, force


def _inertial_observations(robot, ab, names):
    live = ab.array(robot.get_links_inertia()).reshape(-1, 3, 3)
    positions, tensors, principal = [], [], []
    for name in names:
        link = robot.get_link(name)
        desc = link.desc
        positions.append(np.asarray(desc.inertial_pos, dtype=float).reshape(3))
        tensor = np.asarray(desc.inertia, dtype=float).reshape(3, 3)
        if getattr(desc, 'inertial_quat', None) is not None:
            q = np.asarray(desc.inertial_quat, dtype=float).reshape(4)
            R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            tensor = R @ tensor @ R.T
        tensors.append(tensor)
        principal.append(np.linalg.eigvalsh(live[link.idx_local]))
    return dict(e2_names=np.asarray(names), e2_centers=np.asarray(positions),
                e2_tensors=np.asarray(tensors), e2_principal=np.asarray(principal))


class RobustDomain(legacy.Domain):
    """E2 extension of the same single-scene arm, contact and Stand path."""
    def __init__(self, case, resources, ab):
        _require(model_key(case) == ab.robust_model['key'], 'wrong E2 process')
        _require(not case.get('dynamic') or (case.get('release_arm_servo')
                 and case.get('arm_diagnostics')), 'moving arm diagnostics required')
        # The certification covers unmodified collision geometry. Density and
        # COM are verified separately against the effective loaded assembly.
        original = SimpleNamespace(MODEL=ab.robust_origin, array=ab.array, gs=ab.gs)
        super().__init__({**case, 'delay': 0, 'domain': 'E2'}, resources, original)
        self.ab, self.case, self.model = ab, case, ab.robust_model
        self.sensor = DelayedSensors(case)
        live = ab.array(self.robot.get_links_mass()).reshape(-1)
        self.live_mass = float(live.sum())
        self.event = Excitation(case, self.live_mass)
        self.gain = np.tile(case['physical']['leg_gain'], 3)
        self.mu, self.material_changes = None, []
        self._set_friction(0, self.event.initial)
        self.foot_links = [self.robot.get_link(name) for name in FEET]
        self.ground = []
        self.changed_links = {link.name: float(live[link.idx_local]) for link in self.robot.links}
        legacy._verify_mass(self.model, ET.parse(ab.MODEL/'robot.physics.urdf'), self.changed_links)
        names = sorted(legacy._masses(ET.parse(ab.MODEL/'arm.physics.urdf')))
        self.inertias = _inertial_observations(self.robot, ab, names)
        _, _, _, joints, arms, _, _ = resources
        self.active_arm = True
        self.arm_links = {self.robot.get_link(n).idx for n in names}
        self.arm_ids = [i for name, i in zip(joints, arms) if 'claw' not in name]
        _require(len(self.arm_ids) == 12, 'unexpected arm axes')
        self.arm_truth, self.arm_sensed = [], []

    def _set_friction(self, tick, values):
        if self.mu is not None and np.allclose(self.mu, values, rtol=1e-7, atol=1e-8):
            return
        for foot, val in zip(FEET, values, strict=True):
            self.robot.get_link(foot).set_friction(float(val))
        self.mu = read_foot_friction(self.robot, values)
        self.material_changes.append(np.r_[tick, self.mu])

    def _read_arm(self):
        pos = self.ab.array(self.robot.get_dofs_position(dofs_idx_local=self.arm_ids))
        vel = self.ab.array(self.robot.get_dofs_velocity(dofs_idx_local=self.arm_ids))
        self.arm_truth.append(np.r_[pos, vel])

    def arm(self, k):
        if k == 0:
            self._read_arm()
        return super().arm(k)

    def observe(self, k, sample):
        sensed = super().observe(k, sample)
        _require(len(self.arm_truth) == k+1, 'arm sample clock')
        delivered = self.arm_truth[self.sensor.indices[k, 2]].copy()
        self.arm_feedback = (delivered[:12], delivered[12:])
        self.arm_sensed.append(delivered.copy())
        return sensed

    def before_step(self, k, s):
        if k == 0:
            read_foot_friction(self.robot, self.mu)
        mu, force = self.event.sample(k, s)
        self._set_friction(k, mu)
        if force is not None:
            base = self.robot.get_link('base')
            self.robot.apply_links_external_wrench(
                force=force[None], links_idx_local=[base.idx_local],
                ref=self.ab.gs.link_ref_frame.link_COM)
            self.forces.append([k, *force])

    def after_step(self, k):
        super().after_step(k)
        self._read_arm()
        self.ground.append(_forces(self.robot, self.ab.trial_floor, self.foot_links))

    def export(self):
        read_foot_friction(self.robot, self.mu)
        return dict(super().export(), **self.inertias, e2_model=json.dumps(self.model),
                    e2_material=np.asarray(self.material_changes), e2_ground=np.asarray(self.ground),
                    e2_arm_truth=np.asarray(self.arm_truth), e2_arm_sensed=np.asarray(self.arm_sensed),
                    sensor_timestamp=self.sensor.indices[:self.sensor.tick])
