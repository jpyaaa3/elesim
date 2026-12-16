"""The operator surface has to be callable, not just allowlisted.

`reset_simulation` was decorated `@staticmethod` while still taking `self`, so
the dispatcher's `getattr(service, name)(*args)` reached an unbound function and
raised "missing 1 required positional argument: 'self'".  The dispatcher
returned that to the UI and logged nothing, so Respawn looked inert: the intent
arrived, no handler line followed, and there was no way to tell a dropped
request from a raising one.

Being in SERVICE_CALLS is therefore not enough -- the name has to resolve to
something the dispatcher can actually call.
"""

from __future__ import annotations

import importlib.util
import inspect
import threading

import pytest

from elesim_protocol import SERVICE_CALLS, STATE_VALUES, STATE_CALLS

from elesim_pilot.pick.actions import ControlService


def _static_taking_self(cls, name):
    """Names on `cls` that are staticmethods whose first parameter is `self`."""
    raw = inspect.getattr_static(cls, name, None)
    if not isinstance(raw, staticmethod):
        return False
    params = list(inspect.signature(raw.__func__).parameters)
    return bool(params) and params[0] == "self"


def test_no_service_call_is_a_staticmethod_taking_self():
    offenders = [
        name for name in sorted(SERVICE_CALLS)
        if hasattr(ControlService, name) and _static_taking_self(ControlService, name)
    ]
    assert offenders == [], (
        "these resolve to unbound functions, so the dispatcher cannot call them: "
        f"{offenders}"
    )


def test_respawn_sends_sim_reset_before_cleanup_and_fences_old_commands():
    from elesim_protocol import SimMappingConfig

    events: list[object] = []

    class State:
        controls_locked = False
        linear = roll = theta1 = theta2 = 0.0
        target_x = target_y = target_z = 0.0
        target_vx = target_vy = target_vz = 0.0
        claw_closed = False

        def set_q(self, *values):
            events.append(("set_q", values))

        def set_claw_closed(self, value):
            events.append(("claw_closed", value))

        def clear_ik_status(self):
            events.append("clear_ik")

        def set_pick_status(self, **values):
            events.append(("pick_status", values))

    class Client:
        def send_sim_reset(self):
            events.append("sim_reset")

        def send_go2_velocity(self, **values):
            events.append(("go2_velocity", values))

        def send_target_values(self, **values):
            events.append(("arm_target", values))

    service = object.__new__(ControlService)
    service._sim_reset_lock = threading.RLock()
    service._sim_reset_in_progress = threading.Event()
    service._pick_e2e_cancel = threading.Event()
    service._pick_stop_event = threading.Event()
    service._mapping_cfg = SimMappingConfig()
    service.client = Client()
    service.state = State()
    service._gaze_service = type("Gaze", (), {"request_stop": lambda self: events.append("signal_gaze_stop")})()
    service.stop_object_pick = lambda: events.append("stop_object_pick")
    service._schedule_sim_reset_cleanup = lambda: events.append("schedule_cleanup")

    from elesim_pilot.operator import OperatorDispatcher

    result = OperatorDispatcher(service.state, service).handle(
        {"request_id": "respawn", "operation": "service_call", "name": "reset_simulation"}
    )
    assert result["ok"], result

    assert events[0] == "sim_reset"
    assert "schedule_cleanup" in events
    assert "signal_gaze_stop" in events
    assert "stop_object_pick" in events
    assert service._sim_reset_in_progress.is_set()
    # Check both the reset itself and stale commands from a cancelled worker.
    service.send_current_target(source="target", force=True)
    service.send_go2_velocity(vx=0.1, vy=0.0, wz=0.0)
    assert [event for event in events if isinstance(event, tuple)
            and event[0] in {"arm_target", "go2_velocity"}] == []

    service._sim_reset_in_progress.clear()
    service.send_go2_velocity(vx=0.1, vy=0.0, wz=0.0)
    assert events[-1][0] == "go2_velocity"


def test_respawn_signal_interrupts_demo_wait_without_starting_its_next_workflow():
    from types import SimpleNamespace

    from elesim_pilot.gaze.gaze_service import GazeControlService

    events: list[str] = []
    started = threading.Event()
    service = object.__new__(GazeControlService)
    service._demo_thread = None
    service._demo_stop = threading.Event()
    service._stop = threading.Event()
    service.start_walking_gaze = lambda: (events.append("walking_gaze"), started.set())
    service._parent = SimpleNamespace(
        send_go2_velocity=lambda **_kwargs: events.append("zero_velocity"),
        start_mobile_gaze_lji_pick_e2e=lambda: events.append("pick_workflow"),
        start_look_aim_grasp_e2e=lambda: events.append("fallback_workflow"),
    )

    service.start_stop_and_grasp_demo()
    worker = service._demo_thread
    assert started.wait(timeout=1.0)
    service.request_stop()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert events == ["walking_gaze"]


def test_respawn_cleanup_keeps_motion_fenced_until_workers_exit():
    service = object.__new__(ControlService)
    service._sim_reset_lock = threading.RLock()
    service._sim_reset_in_progress = threading.Event()
    service._sim_reset_in_progress.set()
    service._sim_reset_cleanup_pending = True
    service._sim_reset_cleanup_thread = threading.current_thread()
    service._gaze_service = type("Gaze", (), {"stop": lambda self: None})()
    service.stop_pick_e2e = lambda: None
    events = []

    class Worker:
        def join(self, timeout):
            assert service._sim_reset_in_progress.is_set()
            events.append("joined")

    service._sim_reset_live_workers = lambda: [] if "joined" in events else [Worker()]
    service._reset_pilot_readback_after_sim_reset = lambda: events.append("readback")

    service._finish_sim_reset_cleanup()

    assert events == ["joined", "readback"]
    assert service._sim_reset_in_progress.is_set() is False
    assert service._sim_reset_cleanup_pending is False
    assert service._sim_reset_cleanup_thread is None


def test_every_service_call_the_pilot_advertises_exists():
    """A name in the allowlist the pilot cannot resolve fails only when pressed."""
    if importlib.util.find_spec("shapely") is None:
        pytest.skip("Pilot facade requires Shapely 2 for hug geometry")
    from elesim_pilot.main import _ControlFacade

    facade = object.__new__(_ControlFacade)
    facade._service = object.__new__(ControlService)
    unresolved = [name for name in sorted(SERVICE_CALLS) if not callable(getattr(facade, name, None))]
    assert not unresolved, f"not callable on Pilot facade: {unresolved}"


def test_the_dispatcher_reports_a_failing_call_rather_than_swallowing_it(capsys):
    from elesim_pilot.operator import OperatorDispatcher

    class _Boom:
        def torque_off(self):
            raise RuntimeError("nope")

    result = OperatorDispatcher(object(), _Boom()).handle(
        {"request_id": "r1", "operation": "service_call", "name": "torque_off"}
    )
    assert result["ok"] is False
    assert "nope" in result["error"]
    output = capsys.readouterr().out
    assert "service_call torque_off FAILED" in output
    assert "nope" in output


def test_allowlists_do_not_overlap():
    """A name in two lists is dispatched by whichever branch is checked first."""
    assert not (SERVICE_CALLS & STATE_VALUES)
    assert not (SERVICE_CALLS & STATE_CALLS)


def test_legacy_ik_intent_only_prepares_a_curobo_plan():
    pytest.importorskip("shapely")
    from unittest.mock import Mock
    from elesim_pilot.main import _ControlFacade

    facade = object.__new__(_ControlFacade)
    facade._service = object.__new__(ControlService)
    facade._arm_trajectory = Mock(spec=["plan_arm_to_target", "execute_arm_trajectory"])
    facade._arm_trajectory.plan_arm_to_target.return_value = {"phase": "planning"}
    assert facade.start_ik_solve() == {"phase": "planning"}
    facade._arm_trajectory.plan_arm_to_target.assert_called_once_with()
    facade._arm_trajectory.execute_arm_trajectory.assert_not_called()
    assert not hasattr(ControlService, "start_ik_solve")
