from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import elesim_sim.vision.webrtc as webrtc

from elesim_sim.vision.webrtc import (
    LatestFrameTrack,
    configure_h264_packetization,
)


@pytest.fixture
def packetizer(monkeypatch):
    import aiortc.codecs.h264 as h264

    # Both encoder selection and packet configuration mutate process globals.
    monkeypatch.setattr(webrtc, "_H264_RTP_PAYLOAD_MAX", None)
    monkeypatch.setattr(h264, "PACKET_MAX", h264.PACKET_MAX)
    return h264


def _recv(track: LatestFrameTrack):
    return asyncio.run(track.recv())


@pytest.mark.parametrize("device", ["nvidia0", "nvidia2", None])
def test_default_encoder_detects_nonzero_docker_gpu(monkeypatch, device, packetizer):
    import aiortc.codecs as codecs

    for name in ("ELESIM_WEBRTC_ENCODER", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "")
    nodes = [Path("/dev") / device] if device else []
    monkeypatch.setattr(webrtc, "Path", lambda root: SimpleNamespace(glob=lambda pattern: iter(nodes)))
    monkeypatch.setattr(webrtc.av, "codecs_available", {"h264_nvenc"})
    monkeypatch.setattr(webrtc, "_NVENC_ENCODER_CONFIGURED", False)
    monkeypatch.setattr(webrtc, "_ORIGINAL_H264_ENCODER", None)
    monkeypatch.setattr(codecs, "H264Encoder", codecs.H264Encoder)

    assert webrtc.configure_h264_encoder() == ("h264_nvenc" if device else "libx264")


def test_latest_frame_track_uses_black_frame_after_provider_failure() -> None:
    errors: list[str] = []

    def provider() -> np.ndarray:
        raise RuntimeError("camera temporarily unavailable")

    track = LatestFrameTrack(provider, fps=1_000.0, on_error=errors.append)
    frame = _recv(track).to_ndarray(format="bgr24")

    assert frame.shape == (480, 640, 3)
    assert not frame.any()
    assert errors == ["provider: camera temporarily unavailable"]


def test_latest_frame_track_recovers_after_invalid_frame() -> None:
    frames = iter(
        (
            np.zeros((0, 0, 3), dtype=np.uint8),
            np.full((12, 16, 3), 7, dtype=np.uint8),
        )
    )
    errors: list[str] = []
    track = LatestFrameTrack(lambda: next(frames), fps=1_000.0, on_error=errors.append)

    fallback = _recv(track).to_ndarray(format="bgr24")
    recovered = _recv(track).to_ndarray(format="bgr24")

    assert fallback.shape == (480, 640, 3)
    assert not fallback.any()
    assert recovered.shape == (12, 16, 3)
    assert int(recovered.mean()) == 7
    assert errors and errors[0].startswith("encode:")


def test_latest_frame_track_uses_configured_dimensions_during_warmup() -> None:
    errors: list[str] = []
    track = LatestFrameTrack(
        lambda: None,
        fps=1_000.0,
        frame_size=(960, 540),
        on_error=errors.append,
    )

    frame = _recv(track).to_ndarray(format="bgr24")

    assert frame.shape == (540, 960, 3)
    assert not frame.any()
    assert errors == []


def test_latest_frame_track_keeps_configured_dimensions_for_real_frames() -> None:
    source = np.full((12, 16, 3), 7, dtype=np.uint8)
    track = LatestFrameTrack(
        lambda: source,
        fps=1_000.0,
        frame_size=(32, 24),
    )

    frame = _recv(track).to_ndarray(format="bgr24")

    assert frame.shape == (24, 32, 3)
    assert int(frame.mean()) == 7


@pytest.mark.parametrize("requested,expected", [(None, 1000), ("1300", 1200), ("800", 900), ("not-a-number", 1000)])
def test_h264_packet_budget_is_conservative_and_bounded(monkeypatch, packetizer, requested, expected):
    if requested is None:
        monkeypatch.delenv("ELESIM_WEBRTC_RTP_PAYLOAD_MAX", raising=False)
    else:
        monkeypatch.setenv("ELESIM_WEBRTC_RTP_PAYLOAD_MAX", requested)
    assert configure_h264_packetization() == expected
    assert packetizer.PACKET_MAX == expected


@pytest.mark.parametrize(
    "hardware,vp8_only,expected",
    [(True, False, "video/H264"), (True, True, "video/VP8"), (False, False, "video/VP8")],
)
def test_sim_answer_prefers_nvenc_but_keeps_software_and_rtx(
    hardware, vp8_only, expected, monkeypatch
):
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCRtpReceiver
    from aiortc.sdp import SessionDescription

    monkeypatch.setattr(webrtc, "_NVENC_ENCODER_CONFIGURED", hardware)

    async def exchange():
        receiver = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        sender = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            video = receiver.addTransceiver("video", direction="recvonly")
            caps = RTCRtpReceiver.getCapabilities("video").codecs
            video.setCodecPreferences([
                c for c in caps if not vp8_only or c.mimeType in {"video/VP8", "video/rtx"}
            ])
            offer = await receiver.createOffer()
            sender.addTrack(LatestFrameTrack(lambda: None))
            webrtc._prefer_hardware_video(sender)
            await sender.setRemoteDescription(offer)
            answer = await sender.createAnswer()
            codecs = SessionDescription.parse(answer.sdp).media[0].rtp.codecs
            assert codecs[0].mimeType == expected
            assert any(c.mimeType == "video/VP8" for c in codecs)
            assert any(c.mimeType == "video/rtx" and c.parameters["apt"] == codecs[0].payloadType
                       for c in codecs)
        finally:
            await sender.close()
            await receiver.close()

    asyncio.run(exchange())


def test_private_mailbox_snapshot_keeps_pixels_without_an_extra_copy():
    import gc
    import multiprocessing as mp
    from elesim_sim.media.worker import SharedFrameMailbox

    mailbox = SharedFrameMailbox.create(mp.get_context("spawn"), width=32, height=24)
    pixels = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    mailbox.publish(pixels)
    track = LatestFrameTrack(webrtc.PrivateFrameProvider(mailbox.video_snapshot), fps=1000)
    snapshot = track.provider()
    video = _recv(track)
    if hasattr(webrtc.av.VideoFrame, "from_numpy_buffer"):
        assert video.planes[0].buffer_ptr == snapshot.ctypes.data
    del snapshot, track
    mailbox.publish(np.zeros_like(pixels))
    gc.collect()
    np.testing.assert_array_equal(video.to_ndarray(format="bgr24"), pixels)


def test_reusable_frame_provider_is_still_copied():
    pixels = np.ones((24, 32, 3), dtype=np.uint8)
    video = _recv(LatestFrameTrack(lambda: pixels, fps=1000))
    pixels.fill(0)
    assert video.to_ndarray(format="bgr24").all()


def test_nvenc_must_emit_current_frame_or_switch_to_software(monkeypatch):
    from fractions import Fraction
    from aiortc.codecs.h264 import H264Encoder

    buffered = SimpleNamespace(encode=lambda frame: [])
    codec_factory = SimpleNamespace(create=lambda *args: buffered)
    monkeypatch.setattr(webrtc, "av", SimpleNamespace(
        CodecContext=codec_factory, video=webrtc.av.video,
    ))
    encoded = []

    def software(self, frame, force_keyframe):
        encoded.append((frame.pts, force_keyframe))
        yield b"software"

    monkeypatch.setattr(H264Encoder, "_encode_frame", software)
    encoder = webrtc._nvenc_h264_encoder_class()()
    for i in range(2):
        frame = SimpleNamespace(time_base=Fraction(1, 30), width=1280, height=720, pts=i)
        assert list(encoder._encode_frame(frame, False)) == [b"software"]
    assert buffered.options["surfaces"] == "1"
    assert buffered.options["delay"] == "0"
    assert buffered.max_b_frames == 0
    assert encoded == [(0, True), (1, False)]


@pytest.mark.parametrize("reject_update", [False, True])
def test_nvenc_live_rate_preserves_idr_and_retries_unsupported_update(monkeypatch, reject_update):
    from fractions import Fraction

    sessions, pictures = [], []

    class Codec:
        def encode(self, frame):
            if reject_update and self is sessions[0] and self.bit_rate != 1_000_000:
                raise ValueError("driver cannot update live")
            pictures.append((frame.pts, self.bit_rate, frame.pict_type))
            return [b"\x00\x00\x00\x01\x65frame"]

    def create(*args):
        sessions.append(Codec())
        return sessions[-1]

    monkeypatch.setattr(webrtc, "av", SimpleNamespace(
        CodecContext=SimpleNamespace(create=create), video=webrtc.av.video,
    ))
    encoder = webrtc._nvenc_h264_encoder_class()()
    encoder._live_bitrate = True
    for i, (width, rate) in enumerate([
        (1280, 1_000_000), (1280, 1_100_000), (1280, 2_000_000),
        (1280, 500_000), (640, 500_000),
    ]):
        frame = SimpleNamespace(time_base=Fraction(1, 30), width=width, height=720, pts=i)
        encoder.target_bitrate = rate
        assert list(encoder._encode_frame(frame, False)) == [b"\x65frame"]
    assert len(sessions) == (4 if reject_update else 2)
    kind = webrtc.av.video.frame.PictureType
    assert pictures == [
        (0, 1_000_000, kind.I), (1, 1_000_000, kind.NONE),
        (2, 2_000_000, kind.I), (3, 500_000, kind.I), (4, 500_000, kind.I),
    ]


def test_nvenc_reuses_only_same_publication_pixels_and_keeps_independent_timestamps():
    import multiprocessing as mp
    from elesim_sim.media.worker import SharedFrameMailbox

    box = SharedFrameMailbox.create(mp.get_context("spawn"), width=32, height=24)
    provider = webrtc.PrivateFrameProvider(box.video_snapshot)
    track = LatestFrameTrack(provider, fps=30, frame_size=(32, 24))
    cache = webrtc._NvencColors()
    box.publish(np.full(box.shape, 123, np.uint8))
    initial = _recv(track)
    assert cache.convert(initial) is initial
    first = cache.convert(_recv(track))
    first_pixels = provider()
    second = cache.convert(_recv(track))
    assert first_pixels is provider()
    assert first is not second
    assert first.pts == 2 and second.pts == 3
    assert first.time_base == second.time_base
    assert first.planes[0].buffer_ptr == second.planes[0].buffer_ptr
    box.clear()
    assert provider() is None
    assert not cache.convert(_recv(track)).to_ndarray(format="bgr24").any()
    box.publish(np.full(box.shape, 72, np.uint8))
    assert cache.convert(_recv(track)).format.name == "bgr24"
    third = cache.convert(_recv(track))
    assert third.pts == 6
    assert first.planes[0].buffer_ptr != third.planes[0].buffer_ptr
    assert first.to_ndarray()[0, 0] != third.to_ndarray()[0, 0]


def test_nvenc_predicts_repeats_then_returns_to_direct_conversion():
    from fractions import Fraction

    cache = webrtc._NvencColors()
    first, second, third, fourth = (webrtc._Publication() for _ in range(4))
    pictures = []
    for tick, publication in enumerate((first, first, second, second, third, fourth)):
        pixels = np.full((24, 32, 3), 20 * (1 + (first, second, third, fourth).index(publication)), np.uint8)
        frame = webrtc.av.VideoFrame.from_numpy_buffer(pixels, format="bgr24")
        frame.opaque = publication
        frame.pts, frame.time_base = tick, Fraction(1, 30)
        converted = cache.convert(frame)
        assert (converted is frame) == (tick in (0, 5))
        np.testing.assert_array_equal(converted.to_ndarray(format="yuv420p"),
                                      frame.to_ndarray(format="yuv420p"))
        pictures.append(converted)
    assert [f.pts for f in pictures] == list(range(6))
    assert pictures[2].planes[0].buffer_ptr == pictures[3].planes[0].buffer_ptr
