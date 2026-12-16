from __future__ import annotations

import asyncio
import queue
from types import SimpleNamespace

import pytest

from elesim_ui.webrtc import WebRtcVideoReceiver


@pytest.mark.parametrize("factory", [queue.Queue, asyncio.Queue], ids=["thread", "asyncio"])
@pytest.mark.parametrize("end", [False, True], ids=["empty", "end-marker"])
def test_receiver_drops_queued_frames_and_keeps_latest(factory, end):
    pending = factory()
    track = SimpleNamespace(_queue=pending)
    first, latest = object(), object()
    assert WebRtcVideoReceiver._drain_to_latest(track, first) is first
    pending.put_nowait(object())
    pending.put_nowait(latest)
    if end:
        pending.put_nowait(None)
    assert WebRtcVideoReceiver._drain_to_latest(track, first) is latest
    assert pending.empty()
