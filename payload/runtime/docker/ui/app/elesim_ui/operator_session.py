"""Non-blocking operator request pump owned by the UI deployment."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from elesim_protocol import (
    CAPABILITY_SIM_MOCK_HUG,
    DdsRuntimeSettings,
    EndpointDescriptor,
    OPERATOR_OPERATIONS,
    OperatorViewSnapshot,
    PeerClient,
    ProtocolError,
    current_trace_context,
    decode_value,
    encode_value,
)
from elesim_protocol.tracing import sampled_span


ResultCallback = Callable[[Any], None]
ErrorCallback = Callable[[str], None]

_COALESCED_SERVICE_CALLS = frozenset(
    {
        "apply_partial_control_u",
        "send_go2_velocity",
        "update_gaze_stabilizer_config",
    }
)
_RESET_SERVICE_CALL = "reset_simulation"
# Keep one burst of UI requests from monopolising the DDS pump.  The next
# cycle sends the remaining bounded requests after heartbeat/receive have had
# a chance to run again.
_MAX_OUTBOX_FLUSH_PER_CYCLE = 32


@dataclass(frozen=True)
class OperatorStatus:
    dds_online: bool
    pilot_online: bool
    pending_count: int
    last_error: str
    last_snapshot_age_s: float
    last_failure: str = ""
    last_action: str = ""
    pilot_discovered: Optional[bool] = None


@dataclass
class _Request:
    request_id: str
    operation: str
    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    created_at: float
    timeout_s: float
    on_result: Optional[ResultCallback] = None
    on_error: Optional[ErrorCallback] = None
    callback_dropped: Optional[threading.Event] = None
    sent_at: Optional[float] = None
    message_id: str = ""
    pilot_boot: Optional[str] = None
    snapshot_retries: int = 0


class OperatorSession:
    """Own the UI operator request pump and expose thread-safe read caches."""

    def __init__(
        self,
        *,
        ui_id: str,
        pilot_id: str,
        request_timeout_s: float = 1.5,
        snapshot_period_s: float = 0.10,
        pilot_stale_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        settings: Optional[DdsRuntimeSettings] = None,
        peer: Any = None,
        peer_factory: Callable[..., Any] = PeerClient,
        max_pending: int = 256,
        autostart: bool = True,
    ) -> None:
        self.ui_id = str(ui_id)
        self.pilot_id = str(pilot_id)
        self.request_timeout_s = max(0.05, float(request_timeout_s))
        self.snapshot_period_s = max(0.02, float(snapshot_period_s))
        self.pilot_stale_s = max(self.snapshot_period_s * 2.0, float(pilot_stale_s))
        self.clock = clock
        self.settings = settings
        self.peer = peer
        self.peer_factory = peer_factory
        self.max_pending = max(16, int(max_pending))

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._requests: dict[str, _Request] = {}
        self._outbox: OrderedDict[str, None] = OrderedDict()
        self._message_to_request: dict[str, str] = {}
        self._callbacks: deque[tuple[Callable[[Any], None], Any, Optional[threading.Event]]] = deque()
        self._state: dict[str, Any] = {}
        self._service: dict[str, Any] = {}
        self._snapshot_request_id = ""
        self._last_snapshot_requested_at: Optional[float] = None
        self._last_snapshot_at: Optional[float] = None
        self._pilot_boot: Optional[str] = None
        self._dds_online = False
        self._last_error = ""
        self._last_failure = ""
        self._action_id = ""
        self._last_action = ""
        self._last_error_log = ""
        self._last_error_log_at = 0.0
        if autostart:
            self.start()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="ui-operator",
                daemon=True,
            )
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def seed_state(self, values: dict[str, Any]) -> None:
        with self._lock:
            self._state.update(values)

    def state_value(self, name: str, default: Any = None) -> Any:
        with self._lock:
            return self._state.get(str(name), default)

    def service_value(self, name: str, default: Any = None) -> Any:
        with self._lock:
            return self._service.get(str(name), default)

    def dispatch_callbacks(self, *, limit: int = 32) -> None:
        """Run completed request callbacks on the caller's UI thread."""
        for _ in range(max(0, int(limit))):
            with self._lock:
                if not self._callbacks:
                    return
                callback, value, _ = self._callbacks.popleft()
            callback(value)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._requests)

    @property
    def status(self) -> OperatorStatus:
        now = self.clock()
        with self._lock:
            age = (
                float("inf")
                if self._last_snapshot_at is None
                else max(0.0, now - self._last_snapshot_at)
            )
            return OperatorStatus(
                dds_online=self._dds_online,
                pilot_online=self._dds_online and age <= self.pilot_stale_s,
                pilot_discovered=None if self._pilot_boot is None else bool(self._pilot_boot),
                pending_count=len(self._requests),
                last_error=self._last_error,
                last_failure=self._last_failure,
                last_action=self._last_action,
                last_snapshot_age_s=age,
            )

    def _note_action(self, request: _Request, stage: str, error: str = "") -> str:
        """Called under the session lock. Late replies cannot replace newer actions."""
        if request.operation in {"view_snapshot", "snapshot"}:
            return ""
        text = (f"{time.strftime('%Y-%m-%d %H:%M:%S%z')} {request.name} "
                f"[{request.request_id}] {stage}")
        if error:
            self._last_failure = text + " | " + error[:512]
        if request.request_id == self._action_id:
            self._last_action = text
        return text

    def _request_error(self, request: _Request, stage: str, message: str) -> None:
        with self._lock:
            context = self._note_action(request, stage, message)
        # No Pilot log exists for a local rejection. Keep button actions
        # searchable while retaining throttling for periodic traffic.
        if request.operation == "service_call" and request.name not in _COALESCED_SERVICE_CALLS:
            self._record_error(message, context=context)
        else:
            self._record_error(message)
        if request.on_error is not None:
            self._enqueue_callback(request.on_error, message, request.callback_dropped)

    def submit(
        self,
        operation: str,
        name: str = "",
        *args: Any,
        on_result: Optional[ResultCallback] = None,
        on_error: Optional[ErrorCallback] = None,
        callback_dropped: Optional[threading.Event] = None,
        request_timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> str:
        operation = str(operation)
        if operation not in OPERATOR_OPERATIONS:
            raise ValueError(f"unsupported operator operation: {operation}")
        request = _Request(
            request_id=uuid.uuid4().hex,
            operation=operation,
            name=str(name),
            args=tuple(args),
            kwargs=dict(kwargs),
            created_at=self.clock(),
            timeout_s=(
                self.request_timeout_s
                if request_timeout_s is None
                else max(0.05, float(request_timeout_s))
            ),
            on_result=on_result,
            on_error=on_error,
            callback_dropped=callback_dropped,
        )
        with self._lock:
            is_reset = operation == "service_call" and request.name == _RESET_SERVICE_CALL
            if is_reset:
                # Respawn supersedes unsent teleop keep-alives. Remove them
                # and put reset first so an old held-key command cannot follow
                # the reset out of the UI request queue.
                cancelled_ids = {
                    prior_id
                    for prior_id, prior in self._requests.items()
                    if prior.sent_at is None
                    and prior.operation == "service_call"
                    and prior.name == "send_go2_velocity"
                }
                for prior_id in cancelled_ids:
                    prior = self._requests.pop(prior_id, None)
                    self._outbox.pop(prior_id, None)
                    if prior is not None and prior.on_error is not None:
                        self._enqueue_callback(prior.on_error, "preempted by simulation respawn", prior.callback_dropped)
            key = self._coalesce_key(request)
            if key is not None:
                for prior_id, prior in tuple(self._requests.items()):
                    if prior.sent_at is None and self._coalesce_key(prior) == key:
                        self._requests.pop(prior_id, None)
                        self._outbox.pop(prior_id, None)
            if operation == "service_call" and request.name != "send_go2_velocity":
                self._action_id = request.request_id
                self._note_action(request, "queued in UI")
            if len(self._requests) >= self.max_pending:
                message = f"operator request queue is full ({self.max_pending})"
                self._request_error(request, "UI queue full - check DDS connectivity", message)
                return request.request_id
            self._requests[request.request_id] = request
            self._outbox[request.request_id] = None
            if is_reset:
                self._outbox.move_to_end(request.request_id, last=False)
        return request.request_id

    @staticmethod
    def _coalesce_key(request: _Request) -> tuple[str, str] | None:
        if request.operation == "state_set":
            return request.operation, request.name
        if (
            request.operation == "service_call"
            and request.name in _COALESCED_SERVICE_CALLS
        ):
            return request.operation, request.name
        return None

    def request_snapshot(self) -> str:
        with self._lock:
            current = self._snapshot_request_id
            if current and current in self._requests:
                return current
        request_id = self.submit("view_snapshot")
        with self._lock:
            self._snapshot_request_id = request_id
            self._last_snapshot_requested_at = self.clock()
        return request_id

    def _observe_pilot(self, registered: bool, boot: Optional[str]) -> None:
        """Retire read-only evidence on a transport break or Pilot boot change."""
        with self._lock:
            if (self._dds_online and not registered) or boot != self._pilot_boot:
                self._last_snapshot_at = None
                snapshot = self._requests.get(self._snapshot_request_id)
                if snapshot is None or snapshot.sent_at is not None:
                    self._last_snapshot_requested_at = None
                if snapshot is not None and snapshot.sent_at is not None:
                    self._requests.pop(snapshot.request_id)
                    self._outbox.pop(snapshot.request_id, None)
                    self._message_to_request.pop(snapshot.message_id, None)
                    self._snapshot_request_id = ""
            self._dds_online = registered
            self._pilot_boot = boot

    def run_cycle(self, endpoint: Any, *, now: Optional[float] = None) -> None:
        current = self.clock() if now is None else float(now)
        try:
            endpoint.heartbeat()
            # Receiving advances the bounded DDS discovery directory.
            messages = tuple(endpoint.receive(timeout_ms=10))
            # The desktop shares a UiPeerChannel. Dedicated sessions use PeerClient.
            discover = getattr(endpoint, "discover", None) or getattr(
                getattr(endpoint, "node", None), "discover", None)
            boot = None
            if discover is not None:
                matches = [peer.identity.boot_id for peer in discover(role="pilot")
                           if peer.identity.endpoint_id == self.pilot_id and peer.descriptor.role == "pilot"]
                boot = matches[0] if len(matches) == 1 else ""
            self._observe_pilot(bool(endpoint.registered), boot)
            for message in messages:
                self._handle_message(message, now=current)
            self._expire_requests(now=current)
            if self._dds_online and boot != "":
                self._schedule_snapshot(now=current)
                self._flush_outbox(endpoint, now=current)
        except Exception as exc:
            # Transport failure must not suspend intent deadlines or permit
            # a stale outbox to replay commands when discovery recovers.
            self._observe_pilot(False, None)
            self._expire_requests(now=current)
            self._record_error(f"operator transport failed: {exc}")
            raise

    def _run(self) -> None:
        endpoint = self.peer
        owns_endpoint = endpoint is None
        try:
            while not self._stop.is_set():
                if endpoint is None:
                    try:
                        endpoint = self.peer_factory(
                            EndpointDescriptor(self.ui_id, "ui", (CAPABILITY_SIM_MOCK_HUG,)),
                            settings=self.settings,
                            trace_context_provider=current_trace_context,
                        )
                    except Exception as exc:
                        self._dds_online = False
                        self._expire_requests(now=self.clock())
                        self._record_error(f"operator transport unavailable: {exc}")
                        self._stop.wait(1.0)
                        continue
                try:
                    self.run_cycle(endpoint)
                except Exception:
                    self._stop.wait(0.10)
        finally:
            self._dds_online = False
            if endpoint is not None and owns_endpoint:
                endpoint.close()

    def _schedule_snapshot(self, *, now: float) -> None:
        with self._lock:
            pending = self._requests.get(self._snapshot_request_id)
            if pending is not None:
                # Discovery can precede matching of the two volatile control
                # publishers. Only the initial read may retry, within its
                # original deadline and with the same correlation ID.
                if (self._last_snapshot_at is None and pending.sent_at is not None
                        and pending.operation == "view_snapshot"
                        and pending.pilot_boot == self._pilot_boot
                        and pending.snapshot_retries < 2
                        and now - pending.sent_at >= pending.timeout_s / 3):
                    self._outbox.setdefault(pending.request_id, None)
                return
            last = self._last_snapshot_requested_at
            due = last is None or now - last >= self.snapshot_period_s
        if due:
            self.request_snapshot()

    def _flush_outbox(self, endpoint: Any, *, now: float) -> None:
        for _ in range(_MAX_OUTBOX_FLUSH_PER_CYCLE):
            with self._lock:
                if not self._outbox:
                    return
                request_id, _ = self._outbox.popitem(last=False)
                request = self._requests.get(request_id)
            if request is None:
                continue
            if request.sent_at is not None and (
                request.operation != "view_snapshot" or request_id != self._snapshot_request_id
                or request.pilot_boot != self._pilot_boot or self._last_snapshot_at is not None
            ):
                continue
            try:
                payload = {
                    "request_id": request.request_id,
                    "operation": request.operation,
                    "name": request.name,
                    "args": [encode_value(value) for value in request.args],
                    "kwargs": {
                        str(key): encode_value(value)
                        for key, value in request.kwargs.items()
                    },
                }
            except ProtocolError as exc:
                self._complete(request_id, ok=False, error=str(exc), now=now)
                continue
            try:
                with sampled_span(
                    "elesim_ui.operator_session.OperatorSession._flush_outbox",
                    sample_key=f"ui.operator:{request.name}",
                    every=10 if request.name in _COALESCED_SERVICE_CALLS else 1,
                    attributes={
                        "code.function.name": "elesim_ui.operator_session.OperatorSession._flush_outbox",
                        "elesim.flow.id": f"operator:{request.name}",
                        "elesim.operator.name": request.name,
                    },
                    kind="producer",
                ):
                    envelope = endpoint.send(
                        "operator_intent",
                        target_id=self.pilot_id,
                        payload=payload,
                    )
            except Exception:
                # Discovery can report a graph as ready immediately before the
                # selected Pilot boot disappears. Preserve the unsent
                # request so the next cycle can retry it or expire it normally.
                with self._lock:
                    live = self._requests.get(request_id)
                    if live is not None and live.sent_at is None:
                        self._outbox[request_id] = None
                        self._outbox.move_to_end(request_id, last=False)
                raise
            with self._lock:
                live = self._requests.get(request_id)
                if live is not None:
                    if live.sent_at is not None:
                        self._message_to_request.pop(live.message_id, None)
                        live.snapshot_retries += 1
                    self._note_action(live, "sent to Pilot, awaiting reply")
                    live.sent_at = now
                    live.pilot_boot = self._pilot_boot
                    live.message_id = str(envelope.message_id)
                    self._message_to_request[live.message_id] = request_id

    def _handle_message(self, message: Any, *, now: float) -> None:
        payload = dict(message.payload or {})
        if message.message_type == "operator_result":
            if (not self._dds_online or message.source_id != self.pilot_id
                    or (self._pilot_boot is not None and
                        (not self._pilot_boot or message.source_boot_id != self._pilot_boot))):
                return
            request_id = str(payload.get("request_id", ""))
            with self._lock:
                request = self._requests.get(request_id)
                if request is None or request.sent_at is None or request.pilot_boot != self._pilot_boot:
                    return
            try:
                result = decode_value(payload.get("result"))
            except (TypeError, ValueError) as exc:
                self._complete(request_id, ok=False, error=f"operator response invalid: {exc}",
                               stage="Invalid response - check UI and Pilot versions", now=now)
                return
            self._complete(
                request_id,
                ok=bool(payload.get("ok", False)),
                result=result,
                error=str(payload.get("error", "operator request failed")),
                now=now,
            )
        elif message.message_type == "error":
            reply_to = str(payload.get("reply_to", ""))
            with self._lock:
                request_id = self._message_to_request.get(reply_to, "")
            if request_id:
                self._complete(
                    request_id,
                    ok=False,
                    stage="DDS rejected UI request - check endpoint and permissions",
                    error=str(payload.get("reason", "DDS peer rejected operator request")),
                    now=now,
                )

    def _complete(
        self,
        request_id: str,
        *,
        ok: bool,
        result: Any = None,
        error: str = "",
        stage: str = "",
        now: float,
    ) -> None:
        with self._lock:
            request = self._requests.pop(request_id, None)
            if request is None:
                return
            self._outbox.pop(request_id, None)
            if request.message_id:
                self._message_to_request.pop(request.message_id, None)
            if request_id == self._snapshot_request_id:
                self._snapshot_request_id = ""
        if not ok:
            message = error or "operator request failed"
            if request.sent_at is None:
                stage = "UI send unconfirmed - check DDS and request parameters"
            elif not stage:
                stage = "Pilot rejected request - check target, lease and fault details"
            self._request_error(request, stage, message)
            return
        try:
            if request.operation == "view_snapshot":
                view = OperatorViewSnapshot.from_payload(result)
                with self._lock:
                    self._state = dict(view.state)
                    self._service = dict(view.service)
                    self._last_snapshot_at = now
                    self._last_error = ""
            elif request.operation == "state_set":
                with self._lock:
                    self._state[request.name] = decode_value(request.kwargs.get("value"))
            else:
                with self._lock:
                    self._last_snapshot_requested_at = None
            with self._lock:
                self._note_action(request, "Pilot accepted request")
            if request.on_result is not None:
                self._enqueue_callback(request.on_result, result, request.callback_dropped)
        except Exception as exc:
            message = f"operator response invalid: {exc}"
            self._request_error(request, "Invalid response - check UI and Pilot versions", message)

    def _expire_requests(self, *, now: float) -> None:
        with self._lock:
            expired = [
                request_id
                for request_id, request in self._requests.items()
                if now - request.created_at >= request.timeout_s
            ]
        for request_id in expired:
            self._complete(
                request_id,
                ok=False,
                stage="Pilot reply timeout - check target state before retrying",
                error=f"operator request timed out: {request_id}",
                now=now,
            )

    def _record_error(self, message: str, *, context: str = "") -> None:
        value = str(message)
        detail = f"{context} | {value}" if context else value
        now = self.clock()
        with self._lock:
            self._last_error = value
            should_log = (
                detail != self._last_error_log
                or now - self._last_error_log_at >= 5.0
            )
            if should_log:
                self._last_error_log = detail
                self._last_error_log_at = now
        if should_log:
            print(f"[ui-dds] {detail}", flush=True)

    def _enqueue_callback(
        self,
        callback: Callable[[Any], None],
        value: Any,
        dropped: Optional[threading.Event] = None,
    ) -> None:
        """Bound callbacks so a slow UI callback cannot create a backlog."""

        with self._lock:
            if len(self._callbacks) >= self.max_pending:
                _, _, evicted = self._callbacks.popleft()
                if evicted is not None:
                    # Wake the panel without invoking UI code on the DDS thread.
                    evicted.set()
            self._callbacks.append((callback, value, dropped))
