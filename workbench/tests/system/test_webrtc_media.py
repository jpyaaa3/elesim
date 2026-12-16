from __future__ import annotations

import time

import numpy as np

from elesim_sim.media import MediaWorkerClient, VideoStreamSpec
from elesim_sim.vision.webrtc import NamedWebRtcVideoSender
from elesim_ui.webrtc import WebRtcVideoReceiver


def _connect_and_check_streams(sender, receivers, session_id, phase):
    for stream, receiver in receivers.items():
        offer = receiver.create_offer()
        answer = sender.accept_offer(stream, offer["sdp"], offer["type"], None, session_id)
        receiver.accept_answer(answer["sdp"], answer["type"])

    deadline = time.monotonic() + 8.0
    while any(r.latest_bgr is None for r in receivers.values()) and time.monotonic() < deadline:
        time.sleep(0.02)
    for stream, bright, dark in (("observer", 2, 1), ("hand_eye_preview", 1, 2)):
        frame = receivers[stream].latest_bgr
        assert frame is not None, f"{phase} {stream} missing after 8s"
        assert frame.shape == (48, 64, 3), (phase, stream, frame.shape)
        bgr = frame.mean(axis=(0, 1))
        assert bgr[bright] > 150 and bgr[dark] < 40, (phase, stream, bgr)


def test_observer_and_hand_eye_are_independent_real_webrtc_streams() -> None:
    observer = np.zeros((48, 64, 3), dtype=np.uint8)
    observer[:, :, 2] = 220
    hand_eye = np.zeros((48, 64, 3), dtype=np.uint8)
    hand_eye[:, :, 1] = 220
    sender = NamedWebRtcVideoSender(
        {
            "observer": lambda: observer,
            "hand_eye_preview": lambda: hand_eye,
        },
        fps={"observer": 15.0, "hand_eye_preview": 15.0},
    )
    receivers = {
        "observer": WebRtcVideoReceiver(),
        "hand_eye_preview": WebRtcVideoReceiver(),
    }
    all_receivers = list(receivers.values())

    try:
        _connect_and_check_streams(sender, receivers, "integration-session", "initial")
        replacements = {
            "observer": WebRtcVideoReceiver(),
            "hand_eye_preview": WebRtcVideoReceiver(),
        }
        all_receivers.extend(replacements.values())
        _connect_and_check_streams(sender, replacements, "integration-session", "replacement")
        assert all(
            len(sender.senders[stream].peers_by_session["integration-session"]) == 1
            for stream in replacements
        )
    finally:
        for receiver in all_receivers:
            receiver.close()
        sender.close()


def test_private_media_worker_keeps_two_streams_independent() -> None:
    observer = np.zeros((48, 64, 3), dtype=np.uint8)
    observer[:, :, 2] = 220
    hand_eye = np.zeros((48, 64, 3), dtype=np.uint8)
    hand_eye[:, :, 1] = 220
    worker = MediaWorkerClient(
        {
            "observer": VideoStreamSpec("observer", 15.0, 64, 48),
            "hand_eye_preview": VideoStreamSpec("hand_eye_preview", 15.0, 64, 48),
        },
        command_timeout_s=8.0,
    )
    receivers = {
        "observer": WebRtcVideoReceiver(),
        "hand_eye_preview": WebRtcVideoReceiver(),
    }
    try:
        worker.start()
        worker.mailboxes["observer"].publish(observer)
        worker.mailboxes["hand_eye_preview"].publish(hand_eye)
        _connect_and_check_streams(worker, receivers, "worker-session", "worker")
        worker.close_session("worker-session")
    finally:
        for receiver in receivers.values():
            receiver.close()
        worker.close()
