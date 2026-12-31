"""Spawned hand-eye encoder and DDS writer for Sim's asynchronous camera.

FrameDispatchWorker owns the latest pending frame. Its thread copies one
coherent frame into this slot and waits for publication before reusing it.
Neither the render receiver nor the physics thread waits for the writer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import multiprocessing as mp
from multiprocessing.connection import Connection
import threading
import time
from typing import Any

import numpy as np

from .publisher import SimCameraPublisher
from .types import SimCameraFrame


@dataclass(frozen=True)
class _Slot:
    width: int
    height: int
    pixels: Any
    with_depth: bool

    def views(self) -> tuple[np.ndarray, np.ndarray | None]:
        # Depth first keeps uint16 aligned even for an odd number of pixels.
        count = self.width * self.height
        depth = (np.frombuffer(self.pixels, np.uint16, count).reshape(self.height, self.width)
                 if self.with_depth else None)
        color = np.frombuffer(self.pixels, np.uint8, offset=2 * count if self.with_depth else 0)
        return color.reshape(self.height, self.width, 3), depth


def _publisher_main(
    channel: Connection, slot: _Slot, topic: str, options: dict[str, Any]
) -> None:
    with channel:
        try:
            publisher = SimCameraPublisher(topic, **options)
        except Exception as exc:
            channel.send((False, f"{type(exc).__name__}: {exc}"[:512]))
            return
        try:
            color, depth = slot.views()
            color.flags.writeable = False
            if depth is not None:
                depth.flags.writeable = False
            channel.send((True, publisher.bound_endpoint))
            while True:
                metadata, has_depth = channel.recv()
                frame = replace(metadata, color_bgr=color, depth_raw=depth if has_depth else None)
                started = time.perf_counter_ns()
                try:
                    error = "" if publisher.publish(frame) else "DDS dropped the frame"
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"[:512]
                # Even for a rejected frame, the slot is released only here.
                channel.send((frame.seq, error, time.perf_counter_ns() - started))
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass  # The owning Sim process closed the channel.
        finally:
            publisher.close()


class SimCameraPublisherProcess:
    """One outstanding publication, with a bounded startup and shutdown."""

    def __init__(
        self,
        topic: str,
        *,
        width: int,
        height: int,
        startup_timeout_s: float = 30.0,
        publish_timeout_s: float = 1.0,
        **options: Any,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("RGB-D slot dimensions must be positive")
        self.topic = topic
        self.published = self.dropped = 0
        self._copy_ns = self._roundtrip_ns = self._publish_ns = 0
        self._timeout = publish_timeout_s
        self._lock = threading.Lock()
        self._closed = False
        context = mp.get_context("spawn")
        # The legacy raw writer always validates a shaped depth array.
        encoded = str(options.get("wire_format", "")).strip().lower() == "encoded-rgbd-v1"
        with_depth = not encoded or bool(options.get("send_depth", True))
        self._slot_bytes = width * height * (5 if with_depth else 3)
        slot = _Slot(width, height, context.RawArray("B", self._slot_bytes), with_depth)
        self._color, self._depth = slot.views()
        self._channel, child = context.Pipe()
        self._process = context.Process(
            name="sim-rgbd-publisher",
            target=_publisher_main,
            args=(child, slot, topic, options),
            daemon=True,
        )
        started = time.perf_counter_ns()
        try:
            try:
                self._process.start()
            finally:
                child.close()
            self._pid = self._process.pid
            ready, result = self._receive(startup_timeout_s)
            if not ready:
                raise RuntimeError(f"RGB-D publisher startup failed: {result}")
            self.bound_endpoint = result
            self._startup_ns = time.perf_counter_ns() - started
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout_s: float) -> Any:
        if not self._channel.poll(timeout_s):
            raise TimeoutError("RGB-D publisher response timed out")
        try:
            return self._channel.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError("RGB-D publisher disconnected") from exc

    def publish(self, frame: SimCameraFrame) -> bool:
        """Publish from the dispatch thread. An exception fails its flush barrier."""

        with self._lock:
            if self._closed:
                raise RuntimeError("RGB-D publisher is closed")
            try:
                self._publish(frame)
            except Exception:
                self.dropped += 1
                raise
            self.published += 1
            return True

    def _publish(self, frame: SimCameraFrame) -> None:
        color = frame.color_bgr
        depth = frame.depth_raw if self._depth is not None else None
        if (frame.intrinsics.height, frame.intrinsics.width) != self._color.shape[:2]:
            raise ValueError("RGB-D intrinsics do not match the shared slot")
        if color.shape != self._color.shape or color.dtype != np.uint8:
            raise ValueError("RGB-D slot requires matching uint8 BGR pixels")
        if depth is not None and (depth.shape != self._depth.shape or depth.dtype != np.uint16):
            raise ValueError("RGB-D slot requires matching uint16 depth pixels")
        started = time.perf_counter_ns()
        np.copyto(self._color, color, casting="no")
        if depth is not None:
            np.copyto(self._depth, depth, casting="no")
        copied = time.perf_counter_ns()
        self._copy_ns += copied - started
        metadata = replace(frame, color_bgr=None, depth_raw=None)
        try:
            self._channel.send((metadata, depth is not None))
            sequence, error, elapsed = self._receive(self._timeout)
            if sequence != frame.seq:
                raise RuntimeError("RGB-D publisher acknowledged the wrong frame")
        except Exception:
            # Ownership is unknown. Never reuse the slot after a lost ACK.
            self._stop(force=True)
            raise
        self._roundtrip_ns += time.perf_counter_ns() - copied
        self._publish_ns += elapsed
        if error:
            raise RuntimeError(f"RGB-D publication failed for frame {sequence}: {error}")

    def diagnostics(self) -> dict[str, int | float | bool]:
        """Cumulative timings. Round trip includes the child's publication."""

        return {
            "pid": self._pid,
            "closed": self._closed,
            "published": self.published,
            "dropped": self.dropped,
            "slot_bytes": self._slot_bytes,
            "startup_ms": self._startup_ns / 1e6,
            "copy_ms": self._copy_ns / 1e6,
            "roundtrip_ms": self._roundtrip_ns / 1e6,
            "publish_ms": self._publish_ns / 1e6,
        }

    def close(self) -> None:
        with self._lock:
            self._stop(force=False)

    def _stop(self, *, force: bool) -> None:
        if self._closed:
            return
        self._closed = True
        self._channel.close()
        process = self._process
        if process.pid is not None:
            if not force:
                process.join(timeout=1.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=0.4)
            if process.is_alive():
                process.kill()
                process.join(timeout=0.4)
        process.close()
        self._color = self._depth = None
