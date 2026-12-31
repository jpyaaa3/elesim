"""Check per-tick position control outputs and public setter fallback."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.config import load_app_config
from elesim_sim.robot.arm.actuation import PositionActuator
from elesim_sim.robot.arm.gear_chain import bend_groups
from elesim_sim.robot.arm.rates import command_rates
from elesim_sim.robot.arm.xm540 import MotorBank, MotorSettings


_CONFIG = Path(__file__).resolve().parents[4]/"payload/config/sim/config.yaml"


class _Tensor:
    """Small storage double for host-only tests without PyTorch."""
    def __init__(self, values, *, device="cpu", grad=False):
        self.values = values
        self.shape, self.dtype = values.shape, values.dtype
        self.device, self.requires_grad = SimpleNamespace(type=device), grad

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def new_empty(self, shape):
        return _Tensor(np.empty(shape, self.dtype))


class _Entity:
    __module__ = "genesis.engine.entities.rigid_entity.rigid_entity"
    n_dofs = 36

    def __init__(self):
        self._solver = SimpleNamespace(n_envs=0, _requires_grad=False)
        self.speed = _Tensor(np.zeros(4, np.float32))
        self.events = []

    def set_dofs_kp(self, *args, **kwargs):
        pass

    set_dofs_kv = set_dofs_kp

    def get_dofs_position(self, *, dofs_idx_local):
        return np.zeros(len(dofs_idx_local))

    def get_dofs_velocity(self, *, dofs_idx_local):
        self.events.append(("read", dofs_idx_local))
        return self.speed if len(dofs_idx_local) == 4 else np.zeros(len(dofs_idx_local))

    def set_dofs_force_range(self, low, high, *, dofs_idx_local):
        self.events.append(("bounds", dofs_idx_local, low, high))

    def control_dofs_position_velocity(self, position, velocity, *, dofs_idx_local):
        self.events.append(("track", dofs_idx_local, position, velocity))

    def control_dofs_position(self, position, *, dofs_idx_local):
        self.events.append(("position", dofs_idx_local, position))

    def control_dofs_force(self, force, *, dofs_idx_local):
        self.events.append(("disable", dofs_idx_local, force))


def _servo(*, indices=range(12, 26), integrate=False, entity=None):
    cfg = load_app_config(str(_CONFIG))
    params, mapping = cfg.sim_param, cfg.mapping_config
    settings = MotorSettings(position_pid=((100, 4, 0),)*4) if integrate else MotorSettings()
    motors = MotorBank(params, mapping, command_rates(params, mapping), settings)
    entity = entity or _Entity()
    actuator = PositionActuator(entity, indices, [indices[0], *indices[12:]], roll_dof=indices[1],
                                groups=bend_groups(range(2, 12)), motors=motors)
    entity.events.clear()
    return actuator


@pytest.fixture
def storage(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        Tensor=_Tensor, float32=np.float32, float64=np.float64))


def _exercise(servo, tensor, dtype):
    entity = servo.entity
    target = np.linspace(-.1, .1, 14).tolist()
    target[3] = -0.
    velocity = np.linspace(-1., 1., 14)
    prior = None
    for direction in (1., 1., -1.):
        speeds = np.asarray(direction*servo.motors.free * [1., -1., .5, 0.], dtype=dtype)
        entity.speed = tensor(speeds)
        lo, hi = servo.motors.force_bounds(speeds)
        servo.command_trajectory(target, velocity)
        assert [event[:2] for event in entity.events] == [
            ("read", [12, 13, 14, 19]), ("bounds", [12, 13, 14, 19]), ("track", range(12, 26))]
        packets = entity.events[1][2:] + entity.events[2][2:]
        assert len({id(item) for item in packets}) == 4
        if prior is not None:
            assert all(a is b for a, b in zip(prior, packets))
        for actual, expected in zip(packets, (lo, hi, target, velocity), strict=True):
            values = actual.numpy()
            assert values.shape == np.shape(expected) and values.dtype == dtype
            assert values.tobytes() == np.asarray(expected, dtype=dtype).tobytes()
        np.testing.assert_array_equal(servo.lo[servo.drivers], lo)
        np.testing.assert_array_equal(servo.hi[servo.drivers], hi)
        prior = packets
        entity.events.clear()
        # An intervening write can disturb even unchanged commands.
        for packet in packets:
            packet.numpy().fill(np.nan)
    servo.disable()
    event, = entity.events
    assert event[:2] == ("disable", range(12, 26))
    np.testing.assert_array_equal(event[2], np.zeros(14))


def test_refreshes_independent_buffers_even_on_repeated_commands_and_precision_change(storage):
    servo = _servo()
    _exercise(servo, _Tensor, np.float32)
    servo.entity.events.clear()
    _exercise(servo, _Tensor, np.float64)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_torch_storage(dtype):
    torch = pytest.importorskip("torch")
    _exercise(_servo(), torch.from_numpy, dtype)


@pytest.mark.parametrize("case", ["numpy", "proxy", "batched", "grad", "gpu", "sparse",
                                   "short", "integral", "position"])
def test_unsupported_paths_require_no_torch_and_keep_original_setters(case, monkeypatch):
    class Proxy(_Entity):
        pass

    indices = {"sparse": range(8, 36, 2), "short": range(12)}.get(case, range(12, 26))
    servo = _servo(indices=indices, integrate=case == "integral", entity=Proxy() if case == "proxy" else None)
    entity = servo.entity
    if case == "batched":
        entity._solver.n_envs = 1
    elif case == "grad":
        entity._solver._requires_grad = True
    elif case == "numpy":
        entity.speed = np.zeros(4, np.float32)
    elif case == "gpu":
        entity.speed = _Tensor(np.zeros(4), device="cuda")
    monkeypatch.setitem(sys.modules, "torch", None)
    target, velocity = [.001]*len(indices), np.zeros(len(indices))
    if case == "position":
        servo.command(target)
    else:
        servo.command_trajectory(target, velocity)
    assert servo._cpu_inputs is None
    assert entity.events[0] == ("read", servo.motor_dofs)
    assert entity.events[1][:2] == ("bounds", servo.motor_dofs)
    assert all(isinstance(t, np.ndarray) for t in entity.events[1][2:])
    final = entity.events[-1]
    assert list(final[1]) == list(indices)
    if case == "position":
        assert final[0] == "position"
    else:
        assert final[0] == "track" and final[3] is velocity
        if case == "integral":
            assert servo.integral.any()
        else:
            assert final[2] is target


@pytest.mark.parametrize("case", ["precision", "requires_grad", "batch_axis", "target_shape", "int"])
def test_ineligible_input_never_reuses_a_previous_command(case, storage):
    servo = _servo()
    target, velocity = np.zeros(14), np.zeros(14)
    servo.command_trajectory(target, velocity)
    assert servo._cpu_inputs is not None
    entity = servo.entity
    entity.events.clear()
    if case == "precision":
        entity.speed = _Tensor(np.zeros(4, np.float16))
    elif case == "requires_grad":
        entity.speed = _Tensor(np.zeros(4), grad=True)
    elif case == "batch_axis":
        entity.speed = _Tensor(np.zeros((1, 4)))
    elif case == "target_shape":
        target = target.reshape(1, 14)
    else:
        velocity = velocity.astype(int)
    servo.command_trajectory(target, velocity)
    assert entity.events[2][2] is target and entity.events[2][3] is velocity
    assert all(isinstance(t, np.ndarray) for t in entity.events[1][2:])


@pytest.mark.parametrize("change", ["solver", "axes", "entity"])
def test_motor_speed_owns_gather_and_discards_stale_views(monkeypatch, change):
    torch = pytest.importorskip("torch")
    from elesim_sim.simulation.genesis.control_state import _CpuControlViews

    entity = _Entity()
    state = entity._solver.dyn_state = object()
    speeds = torch.arange(entity.n_dofs, dtype=torch.float32, device="cpu")
    view = SimpleNamespace(dq=speeds, matches=lambda e: e._solver.dyn_state is state)
    monkeypatch.setattr(_CpuControlViews, "create", lambda e: view)
    servo = _servo(entity=entity)
    first = servo._motor_speed()
    speeds.add_(10)
    assert first.tolist() == [12., 13., 14., 19.]
    assert servo._motor_speed().tolist() == [22., 23., 24., 29.]
    assert not entity.events
    if change == "solver":
        entity._solver.dyn_state = object()
    elif change == "axes":
        servo.motor_dofs.reverse()
    else:
        servo.entity = _Entity()
        servo.entity._solver.dyn_state = state
    assert servo._motor_speed() is servo.entity.speed
    assert servo._speed_view is None
    assert servo.entity.events == [("read", servo.motor_dofs)]


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_live_motor_velocities_refresh_limits_and_staged_targets(monkeypatch, precision):
    torch = pytest.importorskip("torch")
    from elesim_sim.simulation.genesis.control_state import _CpuControlViews

    entity = _Entity()
    entity._solver.dyn_state = object()
    # A strided solver field must still produce four independent values.
    speeds = torch.zeros((entity.n_dofs, 2), device="cpu", dtype=getattr(torch, precision))[:, 1]
    view = SimpleNamespace(dq=speeds, matches=lambda e: e is entity)
    monkeypatch.setattr(_CpuControlViews, "create", lambda e: view)
    servo = _servo(entity=entity)
    for scale in (.25, -.5):
        values = np.asarray(servo.motors.free * scale, dtype=precision)
        speeds[servo.motor_dofs] = torch.from_numpy(values)
        lower, upper = servo.motors.force_bounds(values)
        target = np.linspace(-.1, .1, 14)
        velocity = np.full(14, scale)
        servo.command_trajectory(target, velocity)
        assert [e[0] for e in entity.events] == ["bounds", "track"]
        for event, expected in zip(entity.events, [(lower, upper), (target, velocity)]):
            for tensor, wanted in zip(event[2:], expected):
                assert tensor.dtype == speeds.dtype
                np.testing.assert_array_equal(tensor.numpy(), np.asarray(wanted, dtype=precision))
        entity.events.clear()


def _bound_outputs(servo, dtype):
    from elesim_sim.robot.arm.cpu_motor import CpuMotorOutputs

    entity = servo.entity
    entity.dof_start = 3
    entity.is_built = True
    entity.sim = SimpleNamespace(coupler=object())
    solver = entity._solver
    solver._subscribers = []
    solver._options = SimpleNamespace(batch_dofs_info=False)
    n = solver.n_dofs = entity.n_dofs + 5
    solver.dyn_state = SimpleNamespace(dofs=SimpleNamespace(
        ctrl_mode=np.full((1, n), -1, np.int32), ctrl_pos=np.full((1, n), -2., dtype),
        ctrl_vel=np.full((1, n), -3., dtype)))
    solver.dyn_info = SimpleNamespace(dofs=SimpleNamespace(force_range=np.full((n, 2), -4., dtype)))
    solver.set_dofs_force_range = entity.set_dofs_force_range
    solver.control_dofs_position_velocity = entity.control_dofs_position_velocity
    gs = SimpleNamespace(device=SimpleNamespace(type="cpu"), use_zerocopy=True,
                         CTRL_MODE=SimpleNamespace(POSITION=2))
    return CpuMotorOutputs(servo, gs, lambda x, **kwargs: _Tensor(x))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bound_arm_refreshes_all_commands_and_only_selected_outputs(monkeypatch, dtype):
    pytest.importorskip("torch")
    servo = _servo()
    entity = servo.entity
    for method in ("control_dofs_position_velocity", "set_dofs_force_range"):
        monkeypatch.setattr(getattr(_Entity, method), "__module__", _Entity.__module__)
    w = servo._cpu_outputs = _bound_outputs(servo, dtype)
    speed = np.zeros(entity.n_dofs, dtype)
    servo._speed_view = (entity, SimpleNamespace(matches=lambda e: e is entity),
                         tuple(servo.motor_dofs), speed, np.array(servo.motor_dofs))
    for gain in (.25, .25, -.5):
        w.mode.fill(-1)
        w.pos.fill(-2.)
        w.vel.fill(-3.)
        w.force.fill(-4.)
        target = np.linspace(-.3, .3, 14)
        velocity = np.full(14, gain)
        velocity[2] = -0.
        speed[servo.motor_dofs] = gain * servo.motors.free
        low, high = servo.motors.force_bounds(speed[servo.motor_dofs])
        servo.command_trajectory(target, velocity)
        assert not entity.events
        forces = np.full_like(w.force, -4.)
        forces[[15, 16, 17, 22]] = np.stack((low, high), axis=1)
        assert w.force.tobytes() == forces.tobytes()
        for out, default, active in ((w.mode, -1, 2), (w.pos, -2., target), (w.vel, -3., velocity)):
            expected = np.full_like(out, default)
            expected[0, 15:29] = active
            assert out.tobytes() == expected.tobytes()


@pytest.mark.parametrize("change", ["rebuilt", "subscriber", "coupler", "range", "precision",
                                   "setter", "batch", "mode", "solver", "unbuilt"])
def test_stale_arm_output_falls_back_before_any_buffer_change(monkeypatch, change):
    pytest.importorskip("torch")
    servo = _servo()
    e = servo.entity
    for method in ("control_dofs_position_velocity", "set_dofs_force_range"):
        monkeypatch.setattr(getattr(_Entity, method), "__module__", _Entity.__module__)
    w = servo._cpu_outputs = _bound_outputs(servo, np.float32)
    servo._speed_view = (e, SimpleNamespace(matches=lambda entity: True), tuple(servo.motor_dofs),
                         np.zeros(e.n_dofs, np.float64 if change == "precision" else np.float32),
                         np.array(servo.motor_dofs))
    saved = [x.tobytes() for x in w.sources]
    if change == "rebuilt":
        e._solver.dyn_info.dofs.force_range = w.force.copy()
    elif change == "subscriber":
        e._solver._subscribers.append(object())
    elif change == "coupler":
        e.sim.coupler = object()
    elif change == "range":
        e.dof_start += 1
    elif change == "setter":
        e._solver.set_dofs_force_range = None
    elif change == "batch":
        e._solver._options.batch_dofs_info = True
    elif change == "mode":
        e._solver.dyn_state.dofs.ctrl_mode = w.mode.copy()
    elif change == "solver":
        e._solver = SimpleNamespace(n_envs=0, _requires_grad=False)
    elif change == "unbuilt":
        e.is_built = False
    servo.command_trajectory(np.ones(14), np.zeros(14))
    assert servo._cpu_outputs is None
    assert [ev[0] for ev in e.events] == ["bounds", "track"]
    assert [x.tobytes() for x in w.sources] == saved


@pytest.mark.parametrize("bad", ["readonly", "precision", "shape", "custom", "repeated", "outside"])
def test_unsupported_motor_storage_rejected_without_writes(monkeypatch, bad):
    from elesim_sim.robot.arm.cpu_motor import CpuMotorOutputs

    servo = _servo()
    for method in ("control_dofs_position_velocity", "set_dofs_force_range"):
        monkeypatch.setattr(getattr(_Entity, method), "__module__", _Entity.__module__)
    w = _bound_outputs(servo, np.float32)
    if bad == "readonly":
        w.force.flags.writeable = False
    elif bad == "precision":
        w.solver.dyn_state.dofs.ctrl_vel = w.vel.astype(np.float64)
    elif bad == "shape":
        w.solver.dyn_info.dofs.force_range = w.force.T
    elif bad == "custom":
        w.solver.set_dofs_force_range = lambda *args: None
    elif bad == "repeated":
        servo.motor_dofs[1] = servo.motor_dofs[0]
    elif bad == "outside":
        servo.motor_dofs[-1] = 0
    with pytest.raises(ValueError):
        CpuMotorOutputs(servo, w.gs, lambda x, **kwargs: _Tensor(x))
    assert np.all(w.force == -4.) and np.all(w.mode == -1)
    assert np.all(w.pos == -2.) and np.all(w.vel == -3.)


def test_motor_speed_read_failure_leaves_bound_outputs_untouched(monkeypatch):
    servo = _servo()
    for method in ("control_dofs_position_velocity", "set_dofs_force_range"):
        monkeypatch.setattr(getattr(_Entity, method), "__module__", _Entity.__module__)
    w = servo._cpu_outputs = _bound_outputs(servo, np.float32)

    def fail(**kwargs):
        raise RuntimeError("speed unavailable")

    monkeypatch.setattr(servo.entity, "get_dofs_velocity", fail)
    with pytest.raises(RuntimeError, match="speed unavailable"):
        servo.command_trajectory(np.ones(14), np.zeros(14))
    assert np.all(w.force == -4.) and np.all(w.mode == -1)
    assert np.all(w.pos == -2.) and np.all(w.vel == -3.)
    assert not servo.entity.events
