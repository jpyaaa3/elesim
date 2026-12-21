"""Keep the ROS wait set and message serialization off Sim's physics interpreter.

Only the Sim DDS thread talks to this child. PeerClient, all authority checks,
local command deadlines and the operator mailbox remain in the parent. One
request may be outstanding, with no retry or replay after a broken connection.
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import platform
import socket
import struct
import time

from elesim_protocol.dds_transport import DdsPeerNode, DdsTransportError
from elesim_protocol.peer import PeerAmbiguityError, PeerError


class SimDdsUnavailable(RuntimeError):
    """Loss of the local peer is terminal for this boot, unlike a DDS send error."""


# This anonymous pair is created before spawn and passed only to our child.
# Never accept pickled data from a listener, a filesystem path or the ROS wire.
_HEADER = struct.Struct("!I")
_MAX_PACKET = 128 * 1024 * 1024  # One control receive batch, never images.
_CALLS = frozenset({"receive", "publish", "heartbeat", "wait_for_activity",
                    "discover", "describe", "resolve", "_diagnostic"})


def _send(sock, obj):
    body = pickle.dumps(obj, protocol=5)
    if len(body) > _MAX_PACKET:
        raise ValueError("oversized local DDS batch")
    sock.sendall(_HEADER.pack(len(body)) + body)
    return len(body) + _HEADER.size


def _read(sock, size, deadline):
    view = memoryview(bytearray(size))
    offset = 0
    while offset < size:
        if deadline is not None:
            # A long GIL hold during engine initialization can deschedule
            # this client even when the reply is already in the kernel.
            # At the deadline drain ready bytes without waiting any longer.
            sock.settimeout(max(0., deadline - time.monotonic()))
        got = sock.recv_into(view[offset:])
        if not got:
            raise EOFError("local DDS channel closed")
        offset += got
    return view


def _receive(sock, deadline=None):
    size, = _HEADER.unpack(_read(sock, _HEADER.size, deadline))
    if not 0 < size <= _MAX_PACKET:
        raise ValueError("invalid local DDS packet")
    return pickle.loads(_read(sock, size, deadline)), size + _HEADER.size


def _serve(sock, factory, descriptor, kwargs):
    with sock:
        node = None
        try:
            node = factory(descriptor, **kwargs)
            _send(sock, (True, (node.descriptor, node.identity, node.settings)))
            while True:
                (op, args, options), _ = _receive(sock)
                if op not in _CALLS:
                    raise RuntimeError("unknown local DDS operation")
                try:
                    value = getattr(node, op)(*args, **options)
                    if op == "receive":
                        value = tuple(value)
                except PeerAmbiguityError as exc:
                    _send(sock, (False, (exc.endpoint_id, exc.candidates)))
                except (DdsTransportError, PeerError, ValueError) as exc:
                    _send(sock, (False, exc))
                else:
                    _send(sock, (True, value))
        except (EOFError, ConnectionError):
            pass
        finally:
            if node is not None:
                node.close()


class _WslPeerNode(DdsPeerNode):
    """Bound each ROS wait to a nonblocking probe on WSL."""

    def wait_for_activity(self, *, timeout_s: float) -> bool:
        if timeout_s <= 0:
            return super().wait_for_activity(timeout_s=0.0)
        # A 10 ms rclpy wait has stalled for >700 ms on WSL under GPU load.
        # Stage at most one callback, just like the ordinary peer. Keep the
        # 350 ms IPC deadline, pump cap and authority checks unchanged.
        deadline = time.monotonic() + timeout_s
        while not super().wait_for_activity(timeout_s=0.0):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.002, remaining))
        return True


class SimDdsNode:
    """PeerClient node_factory for the single Sim control thread."""

    def __init__(self, descriptor, *, settings=None, clock=time.monotonic,
                 wall_clock=time.time, node_factory=DdsPeerNode):
        if node_factory is DdsPeerNode and "microsoft" in platform.release().lower():
            node_factory = _WslPeerNode
        ctx = mp.get_context("spawn")
        self._socket, child = socket.socketpair()
        self._closed = False
        self._bytes = self._calls = 0
        self._process = ctx.Process(
            target=_serve, name="sim-ros-io", daemon=True,
            args=(child, node_factory, descriptor,
                  dict(settings=settings, clock=clock, wall_clock=wall_clock)),
        )
        try:
            try:
                self._process.start()
            finally:
                child.close()
            (ok, identity), _ = _receive(self._socket, time.monotonic() + 2.8)
            if not ok:
                raise SimDdsUnavailable("Sim transport failed to initialize")
            self.descriptor, self.identity, self.settings = identity
        except (EOFError, OSError) as exc:
            self.close()
            raise SimDdsUnavailable("Sim transport failed to initialize") from exc
        except BaseException:
            self.close()
            raise

    @property
    def registered(self):
        return not self._closed and self._process.is_alive()

    def _request(self, op, *args, **kwargs):
        if self._closed:
            raise SimDdsUnavailable("Sim transport is closed")
        try:
            # Includes a partial response (poll alone would not protect recv).
            self._socket.settimeout(0.35)
            sent = _send(self._socket, (op, args, kwargs))
            (ok, value), received = _receive(self._socket, time.monotonic() + 0.35)
            self._calls += 1
            self._bytes += sent + received
        except (OSError, EOFError, ValueError, pickle.PickleError) as exc:
            # Let SimEndpoint revoke the lease immediately, before joining.
            self._socket.close()
            raise SimDdsUnavailable(f"Sim transport lost during {op} ({type(exc).__name__})") from exc
        if not ok:
            if isinstance(value, tuple):
                raise PeerAmbiguityError(*value)
            raise value
        return value

    def heartbeat(self, *, force=False):
        self._request("heartbeat", force=force)

    def receive(self, timeout_ms=0):
        return iter(self._request("receive", timeout_ms=timeout_ms))

    def wait_for_activity(self, *, timeout_s):
        return self._request("wait_for_activity", timeout_s=timeout_s)

    def publish(self, envelope, *, motion=False):
        self._request("publish", envelope, motion=motion)

    def discover(self, *, role="", capability=""):
        return self._request("discover", role=role, capability=capability)

    def describe(self, identity):
        return self._request("describe", identity)

    def resolve(self, endpoint_id):
        return self._request("resolve", endpoint_id)

    def _diagnostic(self, *args, **kwargs):
        self._request("_diagnostic", *args, **kwargs)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._socket.close()
        if self._process.pid is not None:
            self._process.join(timeout=0.65)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=0.35)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=0.35)
        print(f"[sim-dds] local operations={self._calls} bytes={self._bytes}", flush=True)
        self._process.close()
