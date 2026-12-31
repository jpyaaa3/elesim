"""Use the real position actuator and motor envelope with a recording entity."""
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from elesim_sim.robot.arm.actuation import PositionActuator
from elesim_sim.robot.arm.xm540 import MotorBank
from workbench.tests.system.slam_step_actuation import MOTOR_FIELDS, efficient_actuation


class _Tensor:
    def __init__(self, value, *, dtype, device="cpu"):
        self.array = np.asarray(value, dtype=dtype)
        self.shape, self.dtype = self.array.shape, self.array.dtype
        self.device = NS(type=device)
        self.requires_grad = False

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array

    def new_empty(self, shape):
        return _Tensor(np.empty(shape, self.dtype), dtype=self.dtype)


@pytest.fixture
def torch(monkeypatch):
    stub = NS(Tensor=_Tensor, as_tensor=_Tensor, float32=np.float32, float64=np.float64)
    monkeypatch.setitem(sys.modules, "torch", stub)
    return stub


class _Entity:
    n_dofs = 32

    def __init__(self, torch, dtype):
        self.torch, self.dtype = torch, dtype
        self._solver = NS(n_envs=0)
        self.speeds = np.linspace(-.2, .9, self.n_dofs)
        self.writes, self.reads, self.slots = [], [], []
        self.bad = None

    def tensor(self, values):
        return self.torch.as_tensor(values, dtype=self.dtype, device="cpu")

    def get_dofs_velocity(self, *, dofs_idx_local):
        self.reads.append(dofs_idx_local)
        speed = self.tensor(self.speeds[list(dofs_idx_local)])
        if self.bad == "speed" and len(dofs_idx_local) == 4:
            speed.numpy()[2] += .1
        if self.bad == "cuda":
            speed.device.type = "cuda"
        return speed

    def set_dofs_kp(self, *args, **kwargs):
        pass

    set_dofs_kv = set_dofs_kp

    def record(self, name, a, b, axes):
        if isinstance(a, self.torch.Tensor):
            self.slots.append((id(a), id(b)))
        x, y = [self.tensor(value).numpy().copy() if not isinstance(value, self.torch.Tensor)
                else value.numpy().copy() for value in (a, b)]
        self.writes.append((name, tuple(axes), x.tobytes(), y.tobytes()))
        return x, y

    def set_dofs_force_range(self, lo, hi, *, dofs_idx_local):
        self.limits = self.record("bounds", lo, hi, dofs_idx_local)

    def get_dofs_force_range(self, *, dofs_idx_local):
        assert tuple(dofs_idx_local) == self.writes[-1][1]
        result = [self.tensor(x) for x in self.limits]
        if self.bad == "force":
            result[0].numpy()[1] += .01
        return result

    def control_dofs_position_velocity(self, q, dq, *, dofs_idx_local):
        self.record("targets", q, dq, dofs_idx_local)


def _fixture(torch, dtype):
    entity = _Entity(torch, dtype)
    motors = NS(reset=lambda: None, ki=np.zeros(4), kp=np.ones(4), kv=np.ones(4),
                free=np.array([.25, .7, .3, .9]), limit=np.full(4, 2.), effort_per_amp=np.full(4, .5))
    motors.force_bounds = lambda speed: MotorBank.force_bounds(motors, speed)
    servo = PositionActuator(entity, range(12, 26), [12, 24, 25], roll_dof=13,
                             groups=(range(2, 7), range(7, 12)), motors=motors)
    entity.writes.clear()
    mover = NS(control_mode="position", _actuator=servo, entity=entity)
    timing = NS(scene=NS(mover=mover), current={"phase": "warmup"}, rows=[], phase="warmup", in_command=True)
    return timing, servo, entity


def _run(timing, servo, entity):
    q = np.linspace(-.12, .27, 14)
    dq = np.linspace(.02, -.3, 14)
    dq[8] = -0.
    # Identical targets must still refresh both writes as speeds change.
    for phase in ("warmup", "off", "on", "on"):
        timing.phase, timing.current = phase, dict(phase=phase)
        entity.speeds *= -.7
        servo.command_trajectory(list(q), dq)
        timing.rows.append(timing.current)


def _comparison(torch, dtype, verify):
    baseline, original, reference = _fixture(torch, dtype)
    _run(baseline, original, reference)
    timing, servo, entity = _fixture(torch, dtype)
    with efficient_actuation(timing, verify=verify) as probe:
        _run(timing, servo, entity)
    assert servo.entity is entity and entity.writes == reference.writes
    assert len(set(entity.slots)) == 2 and len(entity.slots) == 8
    assert [r for r in entity.reads if isinstance(r, range)] == [servo.dofs]*4
    assert [r for r in entity.reads if not isinstance(r, range)] == [servo.motor_dofs]*(4 if verify else 1)
    assert len({r[2:] for r in entity.writes if r[0] == "bounds"}) > 1
    assert all(row[key] >= 0 for row in timing.rows for key in MOTOR_FIELDS)
    assert [r["motor_verified"] for r in timing.rows] == [True, verify, verify, verify]
    result = probe.report()
    assert result["verified"] == (4 if verify else 1)
    assert result["reads"] == result["force_writes"] == result["target_writes"] == 4
    assert result["motor_dofs"] == (12, 13, 14, 19)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("verify", [False, True])
def test_cpu_buffers_match_all_original_motor_writes(torch, dtype, verify):
    _comparison(torch, dtype, verify)


def test_real_torch_cpu_buffers_when_available():
    library = pytest.importorskip("torch")
    for dtype in (library.float32, library.float64):
        _comparison(library, dtype, True)


@pytest.mark.parametrize("bad,reason,writes", [
    ("cuda", "CPU float tensor", 0), ("speed", "driver speeds", 0), ("force", "applied motor force", 1),
])
def test_invalid_or_changed_readback_aborts_without_retry(torch, bad, reason, writes):
    timing, servo, entity = _fixture(torch, torch.float32)
    entity.bad = bad
    with pytest.raises(AssertionError, match=reason), efficient_actuation(timing, verify=True):
        _run(timing, servo, entity)
    assert servo.entity is entity and len(entity.writes) == writes


def test_detect_aliased_controls_before_target_write(torch):
    timing, servo, entity = _fixture(torch, torch.float32)
    with efficient_actuation(timing) as probe:
        servo.command_trajectory(np.zeros(14), np.zeros(14))
        timing.rows.append(timing.current)
        timing.current = dict(phase="warmup")
        probe.slots = (*probe.slots[:3], probe.slots[2])
        with pytest.raises(AssertionError, match="different position"):
            servo.command_trajectory(np.zeros(14), np.ones(14))
    assert [r[0] for r in entity.writes] == ["bounds", "targets", "bounds"]
    with pytest.raises(AssertionError, match="incomplete"):
        probe.report()


def test_no_substitution_for_missed_tick_or_changed_binding(torch):
    timing, servo, entity = _fixture(torch, torch.float32)
    with efficient_actuation(timing):
        timing.rows.append({})
        with pytest.raises(AssertionError, match="motor read"):
            servo.command_trajectory(np.zeros(14), np.ones(14))
        timing.rows.clear()
        timing.scene.mover.entity = object()
        with pytest.raises(AssertionError, match="binding"):
            servo.command_trajectory(np.zeros(14), np.ones(14))
    assert servo.entity is entity and not entity.writes


def test_disable_still_writes_zero_force_on_the_original_arm(torch):
    timing, servo, entity = _fixture(torch, torch.float32)
    calls = []
    entity.control_dofs_force = lambda values, dofs_idx_local: calls.append((values, dofs_idx_local))
    with efficient_actuation(timing):
        servo.disable()
    assert len(calls) == 1 and calls[0][1] == servo.dofs
    np.testing.assert_array_equal(calls[0][0], np.zeros(14))
