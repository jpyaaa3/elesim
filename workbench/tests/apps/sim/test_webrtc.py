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
