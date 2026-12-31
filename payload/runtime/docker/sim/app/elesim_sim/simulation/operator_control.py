"""Main-thread simulation controls fed by the protocol endpoint."""

from __future__ import annotations

import time

import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable

from elesim_protocol import (
    MockObjectStatePayload,
    SimulationCommandRequest,
    SimulationResultPayload,
    SimulationStatusPayload,
)


_CAMERA_COMMANDS = frozenset({"orbit", "pan", "zoom", "reset_view"})


@dataclass(frozen=True)
class SimulationOperatorCommand:
    request_ids: tuple[str, ...]
    session_id: str
    ui_id: str
    command: str
    arguments: dict[str, Any]

    @classmethod
    def from_request(
        cls,
        request: SimulationCommandRequest,
        *,
        ui_id: str,
    ) -> "SimulationOperatorCommand":
        return cls(
            request_ids=(request.request_id,),
            session_id=request.session_id,
            ui_id=str(ui_id),
            command=request.command,
            arguments=dict(request.arguments),
        )


@dataclass(frozen=True)
class PendingSimulationResult:
    target_id: str
    payload: SimulationResultPayload

    @property
    def request_id(self) -> str:
        return self.payload.request_id


class SimulationOperatorMailbox:
    """Bounded non-blocking command queue shared by DDS and Genesis threads."""

    def __init__(
        self,
        *,
        max_pending: int = 128,
        max_results: int | None = None,
    ) -> None:
        self.max_pending = max(1, int(max_pending))
        self.max_results = max(
            1,
            int(max_results)
            if max_results is not None
            else max(128, self.max_pending * 4),
        )
        self._lock = threading.Lock()
        self._pending: deque[SimulationOperatorCommand] = deque()
        self._results: deque[PendingSimulationResult] = deque()
        self._session: tuple[str, str] = ("", "")
        self.rebuilding = threading.Event()
        self.motion_lock = threading.RLock()
        self._session_enforced = False

    def set_session(self, ui_id: str = "", session_id: str = "") -> None:
        with self._lock:
            self._session = (str(ui_id), str(session_id))
            self._session_enforced = True

    def is_current(self, command: SimulationOperatorCommand) -> bool:
        with self._lock:
            return not self._session_enforced or self._owns_locked(command)

    def _owns_locked(self, command: SimulationOperatorCommand) -> bool:
        return bool(command.session_id) and self._session == (command.ui_id, command.session_id)

    def owns(self, command: SimulationOperatorCommand) -> bool:
        with self._lock:
            return self._owns_locked(command)

    @contextmanager
    def scene_commit(self, command: SimulationOperatorCommand):
        """Serialize the main thread's metadata swap with session replacement."""
        with self._lock:
            if not self._owns_locked(command):
                raise PermissionError("simulation session changed before scene activation")
            # No rendering, transport or mailbox calls under this lock.
            yield

    def enqueue(self, command: SimulationOperatorCommand) -> bool:
        with self._lock:
            if self._pending and self._can_coalesce(self._pending[-1], command):
                self._pending[-1] = self._coalesce(self._pending[-1], command)
                return True
            if len(self._pending) >= self.max_pending:
                return False
            self._pending.append(command)
            return True

    @staticmethod
    def _can_coalesce(
        previous: SimulationOperatorCommand,
        current: SimulationOperatorCommand,
    ) -> bool:
        return (
            current.command in {"orbit", "pan", "zoom"}
            and previous.command == current.command
            and previous.session_id == current.session_id
            and previous.ui_id == current.ui_id
        )

    @staticmethod
    def _coalesce(
        previous: SimulationOperatorCommand,
        current: SimulationOperatorCommand,
    ) -> SimulationOperatorCommand:
        if current.command in {"orbit", "pan"}:
            arguments = {
                key: max(-2.0, min(2.0, float(previous.arguments[key]) + float(current.arguments[key])))
                for key in ("dx", "dy")
            }
        else:
            arguments = {
                "delta": max(
                    -2.0,
                    min(2.0, float(previous.arguments["delta"]) + float(current.arguments["delta"])),
                )
            }
        return replace(
            previous,
            request_ids=previous.request_ids + current.request_ids,
            arguments=arguments,
        )

    def drain(self, *, max_items: int = 64) -> list[SimulationOperatorCommand]:
        with self._lock:
            count = min(max(1, int(max_items)), len(self._pending))
            return [self._pending.popleft() for _ in range(count)]

    def complete(self, command: SimulationOperatorCommand, *, ok: bool, reason: str) -> None:
        with self._lock:
            for request_id in command.request_ids:
                if len(self._results) >= self.max_results:
                    # A disconnected/slow UI must not turn completed camera
                    # commands into an unbounded result backlog.  Results are
                    # acknowledgements; the UI request timeout remains the
                    # retry/failure signal when an old one is evicted.
                    self._results.popleft()
                self._results.append(
                    PendingSimulationResult(
                        target_id=command.ui_id,
                        payload=SimulationResultPayload(
                            request_id=request_id,
                            session_id=command.session_id,
                            command=command.command,
                            ok=bool(ok),
                            reason=str(reason)[:512],
                        ),
                    )
                )

    def take_results(self, *, max_items: int | None = None) -> list[PendingSimulationResult]:
        with self._lock:
            if max_items is None:
                count = len(self._results)
            else:
                count = min(max(0, int(max_items)), len(self._results))
            results = [self._results.popleft() for _ in range(count)]
            return results

    def requeue_results(self, results: Iterable[PendingSimulationResult]) -> None:
        """Put unsent results back at the front without changing their order."""

        pending = tuple(results)
        if not pending:
            return
        with self._lock:
            for result in reversed(pending):
                while len(self._results) >= self.max_results:
                    self._results.pop()
                self._results.appendleft(result)


class SimulationOperatorController:
    """Deterministic simulation state machine; all callbacks run on Genesis thread."""

    def __init__(
        self,
        *,
        reset_environment: Callable[[], None],
        observer_command: Callable[[str, dict[str, Any]], None],
        mock_object_command: Callable[[str, dict[str, Any]], None] | None = None,
        mock_object_status: Callable[[], dict[str, Any]] | None = None,
        mock_hug_cancel: Callable[[str], None] | None = None,
        scene_command: Callable[[SimulationOperatorCommand], str] | None = None,
        debug_markers_enabled: bool = True,
    ) -> None:
        self.reset_environment = reset_environment
        self.observer_command = observer_command
        self.mock_object_command = mock_object_command
        self.mock_object_status = mock_object_status
        self.mock_hug_cancel = mock_hug_cancel
        self.scene_command = scene_command
        self.paused = False
        self.speed = 1.0
        self.debug_markers_enabled = debug_markers_enabled
        self.debug_visible = debug_markers_enabled
        self.arm_ghost = None
        self.arm_ghost_started_at = 0.0
        self.ik_target_position = None
        self.ik_target_direction = None
        self.epoch = 0
        self._steps_remaining = 0
        self._observer_dirty = False

    def apply(self, command: SimulationOperatorCommand) -> tuple[bool, str]:
        name = command.command
        if name in {"load_scene", "clear_scene"}:
            if self.scene_command is None:
                return False, "runtime scene rebuild is unavailable"
            was_paused = self.paused
            self.paused = True
            self._steps_remaining = 0
            self.arm_ghost = None
            self.epoch += 1
            if self.mock_hug_cancel is not None:
                self.mock_hug_cancel("scene rebuild")
            # Failure deliberately keeps the simulation paused.
            reason = self.scene_command(command)
            self.paused = was_paused
            self._observer_dirty = True
            return True, reason
        if name in _CAMERA_COMMANDS:
            self.observer_command(name, dict(command.arguments))
            self._observer_dirty = True
            return True, "view updated"
        if name == "pause":
            self.paused = True
            if self.mock_hug_cancel is not None:
                self.mock_hug_cancel("simulation paused")
            return True, "paused"
        if name == "resume":
            self.paused = False
            self._steps_remaining = 0
            return True, "running"
        if name == "step":
            if not self.paused:
                return False, "single-step requires a paused simulation"
            self._steps_remaining += int(command.arguments["count"])
            return True, "step queued"
        if name == "reset":
            self.reset()
            return True, "reset"
        if name == "set_speed":
            self.speed = float(command.arguments["scale"])
            return True, "speed updated"
        if name == "set_debug_visible":
            visible = bool(command.arguments["visible"])
            if visible and not self.debug_markers_enabled:
                return False, "Debug markers disabled by world.debug.markers"
            if self.debug_visible != visible:
                self.debug_visible = visible
                self._observer_dirty = True
            return True, "debug visibility updated"
        if name == "set_arm_ghost":
            self.arm_ghost = command.arguments["preview"]
            self.arm_ghost_started_at = time.monotonic()
            self._observer_dirty = True
            return True, "Ghost preview updated (display only)"
        if name == "set_ik_target":
            self.ik_target_position = tuple(command.arguments["position"])
            self.ik_target_direction = tuple(command.arguments["direction"])
            self._observer_dirty = True
            return True, "IK target display updated"
        if name in {"spawn_mock_object", "remove_mock_object", "detach_mock_object"}:
            if self.mock_object_command is None:
                return False, "mock object support is unavailable"
            self.mock_object_command(name, dict(command.arguments))
            return True, "mock object updated"
        return False, "unsupported simulation command"

    def reset(self) -> None:
        """Reset the environment while preserving running/paused state."""

        self.arm_ghost = None
        self.reset_environment()
        self.epoch += 1
        self._steps_remaining = 0
        self._observer_dirty = True

    def should_step(self) -> bool:
        if not self.paused:
            return True
        if self._steps_remaining <= 0:
            return False
        self._steps_remaining -= 1
        return True

    def take_observer_dirty(self) -> bool:
        dirty = self._observer_dirty
        self._observer_dirty = False
        return dirty

    def status(self, *, sim_time_s: float) -> SimulationStatusPayload:
        mock_object = None
        if self.mock_object_status is not None:
            mock_object = MockObjectStatePayload.from_payload(self.mock_object_status())
        return SimulationStatusPayload(
            epoch=self.epoch,
            paused=self.paused,
            speed=self.speed,
            debug_visible=self.debug_visible,
            sim_time_s=max(0.0, float(sim_time_s)),
            mock_object=mock_object,
        )


__all__ = [
    "PendingSimulationResult",
    "SimulationOperatorCommand",
    "SimulationOperatorController",
    "SimulationOperatorMailbox",
]
