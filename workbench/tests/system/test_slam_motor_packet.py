"""CPU checks for the diagnostic. No ROS, GPU or Genesis process."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from elesim_sim.robot.arm.actuation import PositionActuator
from workbench.tests.system.measure_slam_motor import _PackedEntity, _stage


class _ArrayPacket:
    """Test double for host and device storage, with optional transfer corruption."""

    def __init__(self, corrupt=False):
        self.values = np.empty(36, dtype=np.float32)
        self.views = np.split(self.values, [4, 8, 22])
        self.corrupt = corrupt

    def copy_(self, source, *, non_blocking):
        assert not non_blocking
        self.values[:] = source.values
        if self.corrupt:
            self.values.view(np.uint32)[-1] ^= 1

    def numpy(self):
        return self.values

    def cpu(self):
        return self


@pytest.mark.parametrize("corrupt", [False, True])
def test_motor_packet_matches_original_writes_before_either_setter(corrupt):
    calls = []
    speed = np.array([0., -.125, .75, -.5], dtype=np.float32)
    motors = NS(reset=lambda: None, settings=NS(profile="normal"), limit=np.ones(4),
                ki=np.zeros(4), kp=np.ones(4), kv=np.ones(4),
                force_bounds=lambda v: (-np.maximum(0., 1+v), np.maximum(0., 1-v)))
    entity = NS(_solver=NS(n_envs=0),
                set_dofs_kp=lambda *a, **kw: None, set_dofs_kv=lambda *a, **kw: None,
                set_dofs_force_range=lambda lo, hi, dofs_idx_local: calls.append((lo, hi, dofs_idx_local)),
                control_dofs_position_velocity=lambda q, dq, dofs_idx_local: calls.append((q, dq, dofs_idx_local)),
                get_dofs_velocity=lambda **kw: speed, get_dofs_force_range=lambda **kw: calls[0][:2])
    servo = PositionActuator(entity, range(6, 20), [6, 18, 19], roll_dof=7,
                             groups=(range(2, 7), range(7, 12)), motors=motors)
    q, dq = np.linspace(-.125, .23, 14), np.linspace(.1, -.1, 14)
    calls.clear()
    servo.command_trajectory(q, dq)
    original = list(calls)
    calls.clear()
    timing = NS(scene=NS(mover=NS(entity=entity)), current={}, phase="warmup")
    proxy = _PackedEntity(servo, timing)
    proxy.host, proxy.packet = _ArrayPacket(), _ArrayPacket(corrupt)
    proxy.slots, proxy.views = proxy.host.views, proxy.packet.views

    def read(*, dofs_idx_local):
        assert dofs_idx_local == original[0][2]
        proxy.reads += 1
        proxy.read_at = 0.
        return speed

    proxy.get_dofs_velocity = read
    servo.entity = proxy
    if corrupt:
        with pytest.raises(AssertionError, match="CUDA packet"):
            servo.command_trajectory(q, dq)
        assert not calls
    else:
        servo.command_trajectory(q, dq)
        assert proxy.checked == proxy.writes == len(calls) - 1 == 1
        for actual, expected in zip(calls, original):
            assert actual[2] == expected[2]
            for field, source in zip(actual[:2], expected[:2]):
                assert field.tobytes() == np.asarray(source, dtype=field.dtype).tobytes()


def test_host_slots_reject_aliases_and_nonfinite_fields():
    slots = _ArrayPacket().views
    fields = [np.full_like(v, i) for i, v in enumerate(slots)]
    with pytest.raises(AssertionError, match="differs"):
        _stage([slots[0], slots[0], *slots[2:]], fields)
    fields[1][0] = np.nan
    with pytest.raises(AssertionError, match="invalid control"):
        _stage(slots, fields)
