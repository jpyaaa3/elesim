"""Current-body touchdown projection reproduces the original solver inputs."""
from dataclasses import replace
from types import SimpleNamespace as Obj

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.locomotion.command import Go2CommandShaper
from elesim_sim.robot.go2.locomotion.types import Go2Command
from elesim_sim.robot.go2.mpc.config import Go2MpcConfig
from elesim_sim.robot.go2.pympc_controller import PyMpcGenesisController
from workbench.research.experiments.go2_repair_transfer_packet import Preview, SnapshotAudit


def prepare(vx, yaw):
    c = Obj(_step_i=0, _entry_effort=np.ones(12), _solver=Obj(backend='jax_mppi'),
            _contact_gait=Obj(blocked=False), _config=Go2MpcConfig(gait_hz=2.2),
            _dt=.01, _walking_recovery=False, _settling=False,
            _nominal_foot_offsets_body=np.array([[.2, .16, -.29], [.2, -.16, -.30],
                                                [-.2, .16, -.29], [-.2, -.16, -.30]]))
    c._loaded_footprint_scale = lambda x: 0.
    c._command_shaper = Go2CommandShaper(current=Go2Command(vx=vx), target=Go2Command(vx, 0., yaw))
    c._command_shaper.update(.01)
    preview = Preview(c, lambda: 456)
    return c, preview


@pytest.mark.parametrize('vx,yaw', [(-.8, -.8), (-.8, .8), (.8, -.8), (.8, .8)])
def test_first_tick_touchdown_exact_for_live_positions_and_both_diagonals(vx, yaw):
    c, preview = prepare(vx, yaw)
    rng = np.random.default_rng(301)

    def reference(*args, **kw):
        return PyMpcGenesisController._predict_touchdowns(c, *args, **kw)

    project = preview.predict(reference)
    for i in range(128):
        base = rng.normal(size=3)
        base[2] = rng.uniform(.25, .34)
        heading = rng.uniform(-np.pi, np.pi)
        rotation = Rotation.from_euler('xyz', [*rng.normal(0., .1, 2), heading]).as_matrix()
        axis = Rotation.from_euler('z', heading).as_matrix()
        speed = axis @ rng.normal([vx, 0., 0.], [.15, .09, .05])
        cmd = np.array([vx, 0., 0.])
        remaining = np.array([0., 1., 1., 0.]) if i % 2 else np.array([1., 0., 0., 1.])
        remaining *= (1.-c._config.gait_duty)/c._config.gait_hz
        args = (base, axis, speed, axis @ cmd, cmd, c._command_shaper.current.yaw_rate,
                remaining, c._config.gait_duty/c._config.gait_hz)
        kw = dict(base_rotation=rotation, com_forward=.02)
        expected = reference(*args, **kw)
        actual = project(*args, **kw)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        actual[0].fill(np.nan)
    assert preview.hit == [456]*128


@pytest.mark.parametrize('changed', ['nominal', 'blocked', 'recovery', 'elapsed', 'scale', 'accel', 'carry'])
def test_unknown_inputs_and_active_hold_keep_the_native_forecast(changed):
    c, preview = prepare(.8, .8)
    remaining = np.array([0., 1., 1., 0.])*(.4/2.2)
    if changed == 'nominal':
        c._nominal_foot_offsets_body[0, 0] += 1.e-12
    elif changed == 'blocked':
        c._contact_gait.blocked = True
    elif changed == 'recovery':
        c._walking_recovery = True
    elif changed == 'elapsed':
        remaining[1] -= .01
    elif changed == 'scale':
        c._config = replace(c._config, foot_placement_scale=1.05)
    elif changed == 'accel':
        c._command_shaper.yaw_accel_radps2 = 2.9
    elif changed == 'carry':
        c._loaded_footprint_scale = lambda x: .5
    native = object()
    project = preview.predict(lambda *a, **kw: native)
    cmd = np.array([.8, 0., 0.])
    result = project(np.zeros(3), np.eye(3), cmd, cmd, cmd, .03, remaining, .6/2.2, com_forward=.01)
    assert result is native and not preview.hit


def test_snapshot_audit_rejects_a_repeat_read_or_prior_packet():
    clock = Obj(tick=32)
    audit = SnapshotAudit(lambda: clock.tick)
    read = audit.read(object)
    sample = audit.watch(audit.sampled)(lambda p: p)
    payload = audit.watch(audit.payload)(lambda *, snapshot: snapshot)
    first = read()
    sample(first)
    payload(snapshot=first)
    assert audit.check([32])[32] == [1, 1, 1]
    clock.tick += 1
    second = read()
    sample(second)
    payload(snapshot=first)
    payload(snapshot=second)
    with pytest.raises(RuntimeError):
        audit.check([33])
    clock.tick += 1
    read()
    sample(payload(snapshot=read()))
    with pytest.raises(RuntimeError):
        audit.check([34])
