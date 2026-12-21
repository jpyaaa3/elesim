from __future__ import annotations

import asyncio
import queue
from types import SimpleNamespace

import pytest

from elesim_ui.webrtc import WebRtcVideoReceiver, _decoded_bgr


@pytest.mark.parametrize("from_loop", [False, True])
def test_close_releases_receiver_loop_even_while_receiver_is_retained(from_loop):
    receiver = WebRtcVideoReceiver()
    if from_loop:
        receiver.loop.call_soon_threadsafe(receiver.close)
        receiver.thread.join(timeout=2)
    else:
        receiver.close()
    assert not receiver.thread.is_alive()
    assert receiver.loop.is_closed()
    receiver.close()


def test_hidden_stream_retains_latest_picture_and_resumes_eager_conversion(monkeypatch):
    import numpy as np
    from elesim_ui import webrtc
    av = pytest.importorskip("av")
    calls = []

    def convert(frame, converter):
        calls.append(frame.pts)
        return _decoded_bgr(frame, converter)

    monkeypatch.setattr(webrtc, "_decoded_bgr", convert)
    receiver = WebRtcVideoReceiver()
    frames = []
    for tick, width in enumerate((64, 64, 64, 46, 46, 46)):
        data = np.full((32, width, 3), 30 * tick, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(data, format="bgr24").reformat(format="yuv420p")
        frame.pts = tick
        frames.append(frame)

    async def receive():
        if receiver.frame_version() == 5:
            assert calls == [0, 3]
            assert receiver.frame_age_s() is not None
            image = receiver.latest_frame_view()
            np.testing.assert_array_equal(image, frames[4].to_ndarray(format="bgr24"))
            assert receiver.latest_bgr is image
            assert not np.shares_memory(image, receiver.latest_frame())
        if receiver.frame_version() == 6:
            raise asyncio.CancelledError
        return frames[receiver.frame_version()]

    try:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(receiver._consume(SimpleNamespace(recv=receive)))
        assert calls == [0, 3, 4, 5]
        np.testing.assert_array_equal(receiver.latest_frame(), frames[5].to_ndarray(format="bgr24"))
    finally:
        receiver.close()


def test_texture_view_converts_only_latest_720p_and_preserves_bgr(monkeypatch):
    import numpy as np
    from elesim_ui import webrtc
    av = pytest.importorskip("av")
    rng = np.random.default_rng(711)
    frames = []
    for tick, (width, height) in enumerate(((1280, 720),) * 3 + ((642, 478),) * 2):
        pixels = rng.integers(0, 256, (height * 3 // 2, width), np.uint8)
        frame = av.VideoFrame.from_ndarray(pixels, format="yuv420p")
        frame.pts = tick
        frames.append(frame)
    converted = []

    def bgr(frame, converter):
        converted.append(frame.pts)
        return _decoded_bgr(frame, converter)

    monkeypatch.setattr(webrtc, "_decoded_bgr", bgr)
    receiver = WebRtcVideoReceiver()

    async def receive():
        index = receiver.frame_version()
        if index == 1:
            assert receiver.latest_texture_view().shape == (720, 1280, 3)
        if index == 3:
            assert converted == [0]
            image = receiver.latest_texture_view()
            assert receiver.latest_texture_view() is image
            assert image.shape == (720, 1280, 4) and image.flags.c_contiguous
            assert (image[:, :, 3] == 255).all()
            expected = frames[2].to_ndarray(format="bgr24")
            np.testing.assert_array_equal(image[:, :, 2::-1], expected)
            np.testing.assert_array_equal(receiver.latest_frame(), expected)
        if index in (4, 5):
            assert receiver.latest_texture_view().shape == (478, 642, 3)
        if index == 5:
            raise asyncio.CancelledError
        return frames[index]

    try:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(receiver._consume(SimpleNamespace(recv=receive)))
        assert converted == [0, 2, 3, 4]
    finally:
        receiver.close()


def test_bgr_upload_retains_each_decoded_plane_across_resolution_changes():
    import gc
    import numpy as np
    av = pytest.importorskip("av")
    converter = av.video.reformatter.VideoReformatter()
    images = []
    rng = np.random.default_rng(104)
    for width in (1280, 46, 640, 1280):
        pixels = rng.integers(0, 256, (32, width, 3), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(pixels, format="bgr24").reformat(format="yuv420p")
        expected = frame.to_ndarray(format="bgr24").copy()
        images.append((_decoded_bgr(frame, converter), expected))
    del converter, frame
    gc.collect()
    for image, expected in images:
        assert image.flags.c_contiguous
        np.testing.assert_array_equal(image, expected)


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
