"""Demo UI intents use only the latest view of the selected Pilot boot."""
from __future__ import annotations

from elesim_protocol.exhibition import DEMO_CONTROL, STOP_ACTIONS, TICKET_TTL_S, DemoCommand
from .operator_session import OperatorSession


class DemoSession(OperatorSession):
    _presented_at = None
    _presented_ticket = ""

    def _retire_reads(self, through=None):
        # A slow response must never replace a newer view or survive a command.
        for key, read in tuple(self._requests.items()):
            if read.operation != "view_snapshot" or (through is not None and read.created_at > through):
                continue
            self._requests.pop(key)
            self._outbox.pop(key, None)
            self._message_to_request.pop(read.message_id, None)
            if key == self._snapshot_request_id:
                self._snapshot_request_id = ""

    def _complete(self, request_id, *, ok, now, **kwargs):
        with self._lock:
            request = self._requests.get(request_id)
            if request and request.operation == "view_snapshot":
                if now - request.created_at >= request.timeout_s:
                    self._retire_reads(request.created_at)
                    return
                super()._complete(request_id, ok=ok, now=now, **kwargs)
                if ok:
                    self._retire_reads(request.created_at)
                return
        super()._complete(request_id, ok=ok, now=now, **kwargs)

    def _schedule_snapshot(self, *, now):
        # A blocked graphics thread must not leave the control owner alive
        # indefinitely just because the DDS worker can still receive.
        with self._lock:
            if self._presented_at is None or now - self._presented_at > TICKET_TTL_S:
                return
            last = self._last_snapshot_requested_at
            if last is not None and now - last < self.snapshot_period_s:
                return
            # Keep a bounded number of independent, read-only samples in flight.
            # Lost replies cannot block the next observation. Writes never retry.
            if sum(r.operation == "view_snapshot" for r in self._requests.values()) >= 4:
                return
            fields = {"displayed_ticket": self._presented_ticket} if self._presented_ticket else {}
            self._snapshot_request_id = self.submit("view_snapshot", request_timeout_s=.35, **fields)
            self._last_snapshot_requested_at = now

    def _observe_pilot(self, registered, boot):
        with self._lock:
            if not registered or boot != self._pilot_boot:
                self._service.clear()
                self._retire_reads()
                self._presented_ticket = ""
                self._last_snapshot_requested_at = None
                self._discard_unsent()
            super()._observe_pilot(registered, boot)

    def _discard_unsent(self, *, keep_stops=False):
        for key in tuple(self._outbox):
            request = self._requests.get(key)
            if request and request.name == DEMO_CONTROL and request.sent_at is None:
                if keep_stops and request.kwargs.get("action") in STOP_ACTIONS:
                    continue
                self._outbox.pop(key)
                self._requests.pop(key)

    def command(self, action, *, displayed_generation=None, **fields):
        with self._lock:
            if action in STOP_ACTIONS:
                self._discard_unsent(keep_stops=True)
            else:
                if not self.status.pilot_online:
                    raise RuntimeError("Waiting for live Pilot")
                if displayed_generation is not None and (
                        not displayed_generation or
                        displayed_generation != self._service.get("arm_trajectory", {}).get("demo_generation")):
                    raise RuntimeError("Control changed. Check the new feedback first")
                ticket = self._service.get("demo_ticket")
                if not ticket:
                    raise RuntimeError("Waiting for fresh Robot feedback")
                fields["ticket"] = ticket
            DemoCommand.from_kwargs(dict(action=action, **fields))
            # Never queue an edit for a future view. After an ACK, the
            # operator pump immediately requests the next snapshot.
            self._service["demo_ticket"] = ""
            self._presented_ticket = ""
            self._retire_reads()
            self._last_snapshot_requested_at = None
            request = self.submit("service_call", DEMO_CONTROL, action=action,
                                  request_timeout_s=TICKET_TTL_S, **fields)
            if action in STOP_ACTIONS - {"sport_stop"} and request in self._outbox:
                self._outbox.move_to_end(request, last=False)
            return request

    def view(self):
        with self._lock:
            self._presented_at = self.clock()
            status = self.status
            self._presented_ticket = self._service.get("demo_ticket", "") if status.pilot_online else ""
            return status, dict(self._service)
