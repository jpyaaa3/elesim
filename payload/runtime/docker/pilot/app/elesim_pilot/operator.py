from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from elesim_protocol import (
    OPERATOR_OPERATIONS,
    OperatorViewSnapshot,
    SERVICE_CALLS,
    STATE_CALLS,
    STATE_VALUES,
    decode_value,
    encode_value,
    state_snapshot,
)


#: Operations the UI polls continuously.  Everything else is a person
#: pressing something, which is worth a line in the log.
_POLL_OPERATIONS = frozenset({"snapshot", "view_snapshot"})
current_request_id = ContextVar("operator_request_id", default="")


class OperatorDispatcher:
    """Execute the protocol's explicitly allowlisted UI intent surface."""

    def __init__(self, state: Any, service: Any) -> None:
        self.state = state
        self.service = service

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_id = str(payload.get("request_id", ""))
        operation = str(payload.get("operation", ""))
        name = str(payload.get("name", ""))
        if not request_id:
            return {"request_id": "", "ok": False, "error": "missing_request_id"}
        if operation not in OPERATOR_OPERATIONS:
            return {"request_id": request_id, "ok": False, "error": "unsupported_operation"}
        try:
            guard = getattr(self.service, "guard_operator_intent", None)
            if callable(guard):
                guard(operation, name)
            args = [decode_value(value) for value in payload.get("args", [])]
            kwargs = {
                str(key): decode_value(value)
                for key, value in dict(payload.get("kwargs", {})).items()
            }
            if operation == "view_snapshot":
                result = self._view_snapshot()
            elif operation == "service_call" and name in SERVICE_CALLS:
                self._reject_during_sim_reset(name)
                if "expected_sim" in kwargs:
                    self.service.require_sim_route(kwargs.pop("expected_sim"))
                if name == "send_go2_velocity":
                    kwargs["teleop"] = True
                token = current_request_id.set(request_id)
                try:
                    result = getattr(self.service, name)(*args, **kwargs)
                finally:
                    current_request_id.reset(token)
            elif operation == "state_call" and name in STATE_CALLS:
                self._reject_during_sim_reset(name)
                result = getattr(self.state, name)(*args, **kwargs)
            elif operation == "state_set" and name in STATE_VALUES:
                self._reject_during_sim_reset(name)
                setattr(self.state, name, kwargs.get("value"))
                result = None
            else:
                raise ValueError(f"operation is not allowlisted: {operation} {name}")
            if operation not in _POLL_OPERATIONS:
                print(f"[operator] {operation} {name} ok request={request_id!r}", flush=True)
            return {"request_id": request_id, "ok": True, "result": encode_value(result)}
        except Exception as exc:
            # Returning the reason to the UI and printing nothing here left the
            # pilot log silent whenever a command failed: an intent arrived, no
            # handler line followed, and there was no way to tell a dropped
            # request from a raising one.  Both look like "the button does
            # nothing".
            print(f"[operator] {operation} {name} FAILED: {exc!r} request={request_id!r}", flush=True)
            return {"request_id": request_id, "ok": False, "error": repr(exc)}

    def _reject_during_sim_reset(self, name: str) -> None:
        if name != "reset_simulation" and bool(
            getattr(self.service, "sim_reset_in_progress", False)
        ):
            raise RuntimeError("simulation respawn is still stopping active workflows")

    def _view_snapshot(self) -> dict[str, Any]:
        host_state = self.service.refresh_host_state()
        service = {
            "object_scan": getattr(self.service, "object_scan", {}),
            "slam_status": getattr(self.service, "slam_status", {}),
            'mobile_manipulation': getattr(self.service, 'mobile_manipulation', {}),
            "arm_trajectory": getattr(self.service, "arm_trajectory", {}),
            "current_host_state": host_state,
            "has_client": self.service.has_client(),
            "current_control_u": self.service.current_control_u(),
            "control_mapping": self.service.control_mapping(),
            "gaze_config": self.service.gaze_config,
            "pick_config": self.service._pick_config_effective(),
            "pick_e2e_running": self.service.pick_e2e_running(),
            "wrap_grasp_running": self.service.wrap_grasp_running(),
            "wrap_grasp_result": self.service.wrap_grasp_result(),
            "available_endpoints": self.service.available_endpoints,
            "active_endpoint": self.service.active_endpoint,
            "imu_models": getattr(self.service, "imu_models", []),
            "floor_calibration_status": (
                self.service.floor_calibration_status()
                if callable(getattr(self.service, "floor_calibration_status", None)) else {}
            ),
            "imu_model_status": (
                self.service.imu_model_status()
                if callable(getattr(self.service, "imu_model_status", None))
                else {}
            ),
        }
        return OperatorViewSnapshot(
            state=state_snapshot(self.state),
            service=service,
        ).to_payload()
