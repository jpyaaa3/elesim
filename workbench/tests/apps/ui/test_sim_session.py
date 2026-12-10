from __future__ import annotations

from collections import deque

import pytest

from elesim_protocol import (
    DdsTransportError,
    Envelope,
    SimulationSessionOpenedPayload,
    SimulationSessionRevokedPayload,
    SimulationResultPayload,
    SimulationStatusPayload,
    TurnCredentials,
    WebRtcSignalPayload,
    make_envelope,
)
from elesim_ui.sim_session import UiSimSession


def test_scan_result_apply_is_bound_to_completed_scan_and_exact_live_sim_boot():
    session = UiSimSession(ui_id='ui-a', sim_id='sim-a', autostart=False)
    session._session_id = 'lease-a'
    session._active_sim_id = 'sim-a'
    session._active_sim_boot_id = 'boot-a'
    session._scene_rebuild_supported = True
    result = {'phase':'completed', 'active':False, 'sim_id':'sim-a', 'sim_boot_id':'boot-a',
        'scene_reference':'job/scene/scene.json', 'scene_revision':'a'*64}
    for patch in ({'phase':'capturing'}, {'active':True}, {'sim_id':'sim-b'}, {'sim_boot_id':'boot-b'}):
        with pytest.raises(ValueError, match='same live Sim'):
            session.load_scan_result({**result, **patch})
    request_id = session.load_scan_result(result)
    command = session._commands.take()
    assert command.request_id == request_id and command.command == 'load_scene'
    assert command.arguments == {'manifest':'job/scene/scene.json', 'expected_revision':'a'*64}
    session._clear_session_locked()
    assert session.active_sim_boot_id == ''
    session.close()


def test_scan_result_cannot_supply_a_missing_or_escaping_scene_reference():
    session = UiSimSession(ui_id='ui-a', sim_id='sim-a', autostart=False)
    session._session_id, session._active_sim_id, session._active_sim_boot_id = 'lease', 'sim-a', 'boot'
    session._scene_rebuild_supported = True
    result = {'phase':'completed', 'sim_id':'sim-a', 'sim_boot_id':'boot', 'scene_revision':'a'*64}
    with pytest.raises(ValueError, match='no published'):
        session.load_scan_result(result)
    with pytest.raises(ValueError):
        session.load_scan_result({**result, 'scene_reference':'../outside/scene.json'})
    assert session.snapshot.pending_commands == 0
    session.close()


def test_scene_commands_require_the_selected_sim_capability_and_are_not_sent_to_old_peers():
    session = UiSimSession(ui_id='ui-a', sim_id='sim-a', autostart=False)
    session._session_id = 'lease-a'
    session._active_sim_id = 'sim-a'
    assert not session.send_command('load_scene', {'manifest': 'scene.json'})
    session._scene_rebuild_supported = True
    assert session.send_command('load_scene', {'manifest': 'scene.json'})
    session._scene_rebuild_supported = False
    client = Endpoint()
    session._flush_commands(client)
    assert not client.sent and session.snapshot.pending_commands == 0
    session.close()


def test_ik_target_sync_is_display_only_latest_and_resends_on_new_session():
    session = UiSimSession(ui_id="ui-display", sim_id="sim-display", autostart=False)
    session.sync_ik_target([.1, .2, .3], [0, 0, 2])
    assert not session._commands  # no session yet
    session._session_id = "lease-a"
    session.sync_ik_target([.1, .2, .3], [0, 0, 2])
    r = session._commands.take()
    assert r.command == "set_ik_target"
    assert r.arguments == {"position": [.1, .2, .3], "direction": [0., 0., 1.]}
    session._commands.complete(r.request_id)
    session.sync_ik_target([.1, .2, .3], [0, 0, 1])
    assert not session._commands
    session._session_id = "lease-b"
    session.sync_ik_target([.1, .2, .3], [0, 0, 1])
    assert session._commands.take().session_id == "lease-b"
    session.close()


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Endpoint:
    def __init__(self) -> None:
        self.registered = True
        self.inbox: deque[Envelope] = deque()
        self.sent: list[tuple[str, dict[str, object], Envelope]] = []
        self.closed = False

    def heartbeat(self) -> None:
        pass

    def receive(self, timeout_ms: int = 0):
        while self.inbox:
            yield self.inbox.popleft()

    def send(self, message_type: str, **kwargs: object) -> Envelope:
        envelope = make_envelope(
            message_type,
            "ui-a",
            target_id=str(kwargs.get("target_id", "server")),
            payload=dict(kwargs.get("payload", {})),
            lease_id=str(kwargs.get("lease_id", "")),
            seq=len(self.sent) + 1,
        )
        self.sent.append((message_type, kwargs, envelope))
        return envelope

    def close(self) -> None:
        self.closed = True


class UndiscoveredEndpoint(Endpoint):
    def has_peer(self, _endpoint_id: str) -> bool:
        return False


class FailingHeartbeatEndpoint(Endpoint):
    def __init__(self) -> None:
        super().__init__()
        self.fail_heartbeat = False

    def heartbeat(self) -> None:
        if self.fail_heartbeat:
            raise DdsTransportError("DDS socket reset")


class Receiver:
    created: list["Receiver"] = []

    def __init__(self) -> None:
        self.latest_bgr = None
        self.stream_name = ""
        self.turn = None
        self.answers: list[tuple[str, str]] = []
        self.closed = False
        self.error_callback = None
        self.created.append(self)

    def create_offer(self, *, turn=None) -> dict[str, str]:
        self.turn = turn
        return {"sdp": "offer-sdp", "type": "offer"}

    def accept_answer(self, sdp: str, answer_type: str) -> None:
        self.answers.append((sdp, answer_type))

    def set_error_callback(self, callback) -> None:
        self.error_callback = callback

    def close(self) -> None:
        self.closed = True


class RejectingObserverReceiver(Receiver):
    def accept_answer(self, sdp: str, answer_type: str) -> None:
        if self.stream_name == "observer":
            raise ValueError("observer SDP rejected")
        super().accept_answer(sdp, answer_type)


class StalledReceiver(Receiver):
    """Connected receiver whose decoder never publishes a frame."""

    def frame_age_s(self) -> float:
        return 9.0


def opened(
    request_id: str,
    *,
    sim_id: str = "sim-a",
    session_id: str = "session-a",
    turn: TurnCredentials | None = None,
) -> Envelope:
    payload = SimulationSessionOpenedPayload(
        request_id=request_id,
        session_id=session_id,
        sim_id=sim_id,
        streams=("observer", "hand_eye_preview"),
        turn=turn,
    )
    return make_envelope(
        "simulation_session_opened",
        sim_id,
        target_id="ui-a",
        payload=payload.to_payload(),
        lease_id=session_id,
        seq=1,
    )


def answer(stream: str, *, session_id: str = "session-a") -> Envelope:
    payload = WebRtcSignalPayload(
        session_id=session_id,
        stream=stream,
        signal="answer",
        sdp=f"{stream}-answer",
        type="answer",
    )
    return make_envelope(
        "webrtc_signal",
        "sim-a",
        target_id="ui-a",
        payload=payload.to_payload(),
        lease_id=session_id,
        seq=2,
    )


def new_session(clock: Clock | None = None) -> UiSimSession:
    return UiSimSession(
        ui_id="ui-a",
        sim_id="sim-a",
        receiver_factory=Receiver,
        clock=clock or Clock(),
        autostart=False,
    )


def test_session_waits_for_sim_grant_before_creating_two_offers() -> None:
    Receiver.created.clear()
    endpoint = Endpoint()
    session = new_session()

    session.run_cycle(endpoint)
    assert [kind for kind, _kwargs, _message in endpoint.sent] == [
        "open_simulation_session"
    ]
    assert Receiver.created == []

    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    turn = TurnCredentials(
        urls=("turn:relay.example:3478",),
        username="user",
        credential="secret",
        expires_at=1234.0,
    )
    endpoint.inbox.append(opened(str(request_id), turn=turn))
    session.run_cycle(endpoint)

    offers = [entry for entry in endpoint.sent if entry[0] == "webrtc_signal"]
    assert len(offers) == 2
    assert {
        entry[1]["payload"]["stream"] for entry in offers
    } == {"observer", "hand_eye_preview"}
    assert all(receiver.turn == turn for receiver in Receiver.created)
    assert session.active_sim_id == "sim-a"
    assert session.connected_streams == ()


def test_session_reports_descriptor_wait_without_sending_until_sim_is_discovered() -> None:
    endpoint = UndiscoveredEndpoint()
    session = new_session()

    session.run_cycle(endpoint)

    assert endpoint.sent == []
    assert "endpoint descriptor" in session.last_error


def test_open_request_is_retried_after_a_lost_reply() -> None:
    clock = Clock()
    endpoint = Endpoint()
    session = UiSimSession(
        ui_id="ui-a",
        sim_id="sim-a",
        receiver_factory=Receiver,
        retry_s=0.5,
        open_timeout_s=2.0,
        clock=clock,
        autostart=False,
    )

    session.run_cycle(endpoint)
    assert [entry[0] for entry in endpoint.sent] == [
        "open_simulation_session"
    ]

    clock.now = 2.1
    session.run_cycle(endpoint)
    assert "open timed out" in session.last_error
    assert [entry[0] for entry in endpoint.sent] == [
        "open_simulation_session"
    ]

    clock.now = 2.6
    session.run_cycle(endpoint)
    assert [entry[0] for entry in endpoint.sent] == [
        "open_simulation_session",
        "open_simulation_session",
    ]


def test_scene_build_errors_back_off_open_requests() -> None:
    clock = Clock()
    endpoint = Endpoint()
    session = new_session(clock)

    session.run_cycle(endpoint)

    def reject_open() -> None:
        request = endpoint.sent[-1][2]
        endpoint.inbox.append(
            make_envelope(
                "error",
                "sim-a",
                target_id="ui-a",
                payload={
                    "reply_to": request.message_id,
                    "reason": "simulation session unavailable: scene is still building",
                },
                seq=len(endpoint.sent) + 1,
            )
        )
        session.run_cycle(endpoint)

    reject_open()
    clock.now = 0.5
    session.run_cycle(endpoint)
    assert (
        len(
            [
                entry
                for entry in endpoint.sent
                if entry[0] == "open_simulation_session"
            ]
        )
        == 2
    )

    reject_open()
    clock.now = 1.0
    session.run_cycle(endpoint)
    assert (
        len(
            [
                entry
                for entry in endpoint.sent
                if entry[0] == "open_simulation_session"
            ]
        )
        == 2
    )

    clock.now = 1.5
    session.run_cycle(endpoint)
    assert (
        len(
            [
                entry
                for entry in endpoint.sent
                if entry[0] == "open_simulation_session"
            ]
        )
        == 3
    )


def test_stream_becomes_connected_only_after_its_answer_is_accepted() -> None:
    Receiver.created.clear()
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)

    endpoint.inbox.append(answer("observer"))
    session.run_cycle(endpoint)

    assert session.connected_streams == ("observer",)
    observer = session.receiver("observer")
    assert observer.answers == [("observer-answer", "answer")]


def test_missing_stream_answer_is_retried_without_disturbing_connected_stream() -> None:
    Receiver.created.clear()
    clock = Clock()
    endpoint = Endpoint()
    session = new_session(clock)
    session.run_cycle(endpoint)
    request_id = str(endpoint.sent[0][1]["payload"]["request_id"])
    endpoint.inbox.append(opened(request_id))
    session.run_cycle(endpoint)
    endpoint.inbox.append(answer("observer"))
    session.run_cycle(endpoint)

    clock.now = 8.1
    session.run_cycle(endpoint)
    assert session.connected_streams == ("observer",)
    assert "hand_eye_preview WebRTC answer timed out" in session.last_error

    clock.now = 8.6
    session.run_cycle(endpoint)
    offers = [
        entry
        for entry in endpoint.sent
        if entry[0] == "webrtc_signal"
        and entry[1]["payload"]["stream"] == "hand_eye_preview"
    ]
    assert len(offers) == 2
    assert Receiver.created[1].closed is True
    assert Receiver.created[0].closed is False


def test_media_stream_error_retries_only_the_failed_stream() -> None:
    Receiver.created.clear()
    clock = Clock()
    endpoint = Endpoint()
    session = new_session(clock)
    session.run_cycle(endpoint)
    request_id = str(endpoint.sent[0][1]["payload"]["request_id"])
    endpoint.inbox.append(opened(request_id))
    session.run_cycle(endpoint)
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))
    session.run_cycle(endpoint)

    observer = Receiver.created[0]
    hand_eye = Receiver.created[1]
    assert session.connected_streams == ("observer", "hand_eye_preview")
    assert observer.error_callback is not None

    observer.error_callback("receive: MediaStreamError")
    assert session.connected_streams == ("hand_eye_preview",)
    assert session.snapshot.session_id == "session-a"

    clock.now = 0.5
    session.run_cycle(endpoint)
    offers = [
        entry
        for entry in endpoint.sent
        if entry[0] == "webrtc_signal"
        and entry[1]["payload"]["stream"] == "observer"
    ]
    assert len(offers) == 2
    assert observer.closed is True
    assert hand_eye.closed is False


@pytest.mark.parametrize("offer_fails", (False, True))
def test_stream_retry_backoff_is_shared_and_bounded(offer_fails) -> None:
    Receiver.created.clear()
    clock = Clock()
    endpoint = Endpoint()
    session = new_session(clock)
    session.run_cycle(endpoint)
    endpoint.inbox.append(opened(str(endpoint.sent[0][1]["payload"]["request_id"])))
    session.run_cycle(endpoint)
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))
    session.run_cycle(endpoint)
    observer, hand_eye = Receiver.created

    class RetryReceiver(Receiver):
        def create_offer(self, *, turn=None):
            if offer_fails:
                raise RuntimeError("offer failed")
            return super().create_offer(turn=turn)

    session.receiver_factory = RetryReceiver
    observer.error_callback("retry observer")
    for attempt in range(1, 21):
        clock.now = session._stream_retry_at["observer"]
        session.run_cycle(endpoint)
        assert session._stream_retry_count["observer"] == min(attempt, 16)
        if not offer_fails:
            assert "observer" not in session._stream_retry_at
            clock.now += 8.0
            session.run_cycle(endpoint)
            assert "observer WebRTC answer timed out" in session.last_error
        assert session._stream_retry_at["observer"] - clock.now == min(0.5 * 2**attempt, 5)
        assert session.snapshot.session_id == "session-a"
        assert session.connected_streams == ("hand_eye_preview",)
        assert not hand_eye.closed
        if offer_fails:
            assert Receiver.created[-1].closed

    session.receiver_factory = Receiver
    clock.now = session._stream_retry_at["observer"]
    session.run_cycle(endpoint)
    endpoint.inbox.append(answer("observer"))
    session.run_cycle(endpoint)
    assert session.connected_streams == ("observer", "hand_eye_preview")
    assert "observer" not in session._stream_retry_count
    assert "observer" not in session._stream_retry_at


def test_connecting_stream_uses_transport_deadline_and_retries_until_first_frame() -> None:
    clock = Clock()
    endpoint = Endpoint()
    session = new_session(clock)
    session.run_cycle(endpoint)
    endpoint.inbox.append(opened(str(endpoint.sent[0][1]["payload"]["request_id"])))
    session.run_cycle(endpoint)

    first = session.receiver("observer")
    first.connection_state = "connecting"
    first.frame_age_s = lambda: None
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))
    session.run_cycle(endpoint)

    clock.now = 15.0
    session.run_cycle(endpoint)
    assert session.connected_streams == ("hand_eye_preview",)
    assert not first.closed
    assert "observer" not in session._stream_retry_at

    clock.now = 30.0
    session.run_cycle(endpoint)
    assert "ICE/DTLS connection timed out" in session.last_error
    clock.now = session._stream_retry_at["observer"]
    session.run_cycle(endpoint)
    second = session.receiver("observer")
    assert first.closed and second is not first
    second.connection_state = "connecting"
    second.frame_age_s = lambda: None
    endpoint.inbox.append(answer("observer"))
    session.run_cycle(endpoint)
    assert session._stream_retry_count["observer"] == 1
    first.error_callback("connection: closed")
    assert "observer" not in session._stream_retry_at

    clock.now += 20.0
    second.connection_state = "connected"
    session.run_cycle(endpoint)
    assert session.connected_streams == ("hand_eye_preview",)
    clock.now += 7.9
    session.run_cycle(endpoint)
    assert "observer" not in session._stream_retry_at
    second.frame_age_s = lambda: .1
    session.run_cycle(endpoint)
    assert session.connected_streams == ("observer", "hand_eye_preview")
    assert "observer" not in session._stream_retry_count


def test_connected_stream_has_separate_first_frame_deadline() -> None:
    clock = Clock()
    endpoint = Endpoint()
    session = new_session(clock)
    session.run_cycle(endpoint)
    endpoint.inbox.append(opened(str(endpoint.sent[0][1]["payload"]["request_id"])))
    session.run_cycle(endpoint)
    observer = session.receiver("observer")
    observer.connection_state = "connecting"
    observer.frame_age_s = lambda: None
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))
    session.run_cycle(endpoint)
    clock.now = 20.0
    observer.connection_state = "connected"
    session.run_cycle(endpoint)
    clock.now = 28.0
    session.run_cycle(endpoint)
    assert "observer WebRTC first frame timed out" in session.last_error
    assert session.connected_streams == ("hand_eye_preview",)


def test_connected_stream_without_decoded_frames_is_restarted_independently() -> None:
    Receiver.created.clear()
    clock = Clock()
    endpoint = Endpoint()
    session = UiSimSession(
        ui_id="ui-a",
        sim_id="sim-a",
        receiver_factory=StalledReceiver,
        retry_s=0.5,
        clock=clock,
        autostart=False,
    )
    session.run_cycle(endpoint)
    request_id = str(endpoint.sent[0][1]["payload"]["request_id"])
    endpoint.inbox.append(opened(request_id))
    session.run_cycle(endpoint)
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))

    # The answer/ICE state alone must not keep a decoder-stalled stream marked
    # LIVE.  The watchdog schedules only the affected m-line.
    session.run_cycle(endpoint)
    assert session.connected_streams == ()
    assert "without a decoded frame" in session.last_error

    clock.now = 0.5
    session.run_cycle(endpoint)
    retries = [
        entry
        for entry in endpoint.sent
        if entry[0] == "webrtc_signal"
        and entry[1]["payload"]["stream"] in {"observer", "hand_eye_preview"}
    ]
    assert len(retries) == 4


@pytest.mark.parametrize("stream", ["observer", "hand_eye_preview"])
def test_retry_notice_clears_only_after_its_stream_decodes_a_fresh_frame(stream) -> None:
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = str(endpoint.sent[0][1]["payload"]["request_id"])
    endpoint.inbox.append(opened(request_id))
    session.run_cycle(endpoint)
    receiver = session.receiver(stream)
    receiver.frame_age_s = lambda: None
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))
    notice = f"{stream} WebRTC negotiation retry sent"
    session._set_error(notice)
    session.run_cycle(endpoint)
    assert session.last_error == notice

    receiver.frame_age_s = lambda: 0.1
    session.run_cycle(endpoint)
    assert session.last_error == ""

    session._set_error("simulation command rejected")
    session.run_cycle(endpoint)
    assert session.last_error == "simulation command rejected"

    other = "hand_eye_preview" if stream == "observer" else "observer"
    session._set_error(f"{other} WebRTC negotiation retry sent")
    session.run_cycle(endpoint)
    assert session.last_error == f"{other} WebRTC negotiation retry sent"


def test_stream_answer_failure_keeps_other_video_stream_and_reports_reason() -> None:
    Receiver.created.clear()
    endpoint = Endpoint()
    session = UiSimSession(
        ui_id="ui-a",
        sim_id="sim-a",
        receiver_factory=RejectingObserverReceiver,
        clock=Clock(),
        autostart=False,
    )
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))

    # One bad m-line must not escape run_cycle and tear down the DDS session.
    session.run_cycle(endpoint)

    assert session.snapshot.session_id == "session-a"
    assert session.connected_streams == ("hand_eye_preview",)
    assert "observer WebRTC answer rejected" in session.last_error


def test_transport_reset_discards_stale_session_and_receivers() -> None:
    Receiver.created.clear()
    endpoint = FailingHeartbeatEndpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = str(endpoint.sent[0][1]["payload"]["request_id"])
    endpoint.inbox.append(opened(request_id))
    session.run_cycle(endpoint)
    receivers = tuple(Receiver.created)
    assert session.snapshot.session_id == "session-a"

    endpoint.fail_heartbeat = True
    with pytest.raises(DdsTransportError, match="DDS socket reset"):
        session.run_cycle(endpoint)

    assert session.snapshot.session_id == ""
    assert session.active_sim_id == ""
    assert session.connected_streams == ()
    assert all(receiver.closed for receiver in receivers)
    assert "simulation transport failed" in session.last_error


def test_turn_refresh_replaces_both_peers_without_reopening_the_session() -> None:
    Receiver.created.clear()
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = str(endpoint.sent[0][1]["payload"]["request_id"])
    first_turn = TurnCredentials(
        urls=("turn:relay.example:3478",),
        username="first",
        credential="first-secret",
        expires_at=1000.0,
    )
    second_turn = TurnCredentials(
        urls=("turn:relay.example:3478",),
        username="second",
        credential="second-secret",
        expires_at=2000.0,
    )
    endpoint.inbox.append(opened(request_id, turn=first_turn))
    session.run_cycle(endpoint)
    endpoint.inbox.extend((answer("observer"), answer("hand_eye_preview")))
    session.run_cycle(endpoint)
    old_receivers = tuple(Receiver.created)
    assert session.connected_streams == ("observer", "hand_eye_preview")

    endpoint.inbox.append(opened(request_id, turn=second_turn))
    session.run_cycle(endpoint)

    offers = [entry for entry in endpoint.sent if entry[0] == "webrtc_signal"]
    assert len(offers) == 4
    assert len(Receiver.created) == 4
    assert all(receiver.closed for receiver in old_receivers)
    assert all(receiver.turn == second_turn for receiver in Receiver.created[-2:])
    assert session.snapshot.session_id == "session-a"
    assert session.connected_streams == ()

    endpoint.inbox.append(opened(request_id, turn=second_turn))
    session.run_cycle(endpoint)
    assert len(Receiver.created) == 4


def test_failed_turn_refresh_keeps_the_working_receivers() -> None:
    Receiver.created.clear()
    endpoint = Endpoint()
    calls = 0

    def receiver_factory() -> Receiver:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("replacement receiver failed")
        return Receiver()

    session = UiSimSession(
        ui_id="ui-a",
        sim_id="sim-a",
        receiver_factory=receiver_factory,
        clock=Clock(),
        autostart=False,
    )
    session.run_cycle(endpoint)
    request_id = str(endpoint.sent[0][1]["payload"]["request_id"])
    first_turn = TurnCredentials(
        urls=("turn:relay.example:3478",),
        username="first",
        credential="first-secret",
        expires_at=1000.0,
    )
    second_turn = TurnCredentials(
        urls=("turn:relay.example:3478",),
        username="second",
        credential="second-secret",
        expires_at=2000.0,
    )
    endpoint.inbox.append(opened(request_id, turn=first_turn))
    session.run_cycle(endpoint)
    old_receivers = tuple(Receiver.created)

    endpoint.inbox.append(opened(request_id, turn=second_turn))
    session.run_cycle(endpoint)

    assert session.active_sim_id == "sim-a"
    assert all(
        session.receiver(stream) in old_receivers
        for stream in ("observer", "hand_eye_preview")
    )
    assert all(not receiver.closed for receiver in old_receivers)
    assert "replacement receiver failed" in session.last_error


def test_commands_use_the_independent_simulation_session_lease() -> None:
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)

    command_id = session.send_command("orbit", {"dx": 0.25, "dy": -0.5})
    session.run_cycle(endpoint)

    command = [entry for entry in endpoint.sent if entry[0] == "simulation_command"][-1]
    assert command_id
    assert command[1]["target_id"] == "sim-a"
    assert command[1]["lease_id"] == "session-a"
    assert command[1]["payload"] == {
        "schema_version": 1,
        "request_id": command_id,
        "session_id": "session-a",
        "command": "orbit",
        "arguments": {"dx": 0.25, "dy": -0.5},
    }


def test_command_backlog_counts_inflight_commands_and_stays_bounded() -> None:
    endpoint = Endpoint()
    session = UiSimSession(
        ui_id="ui-a",
        sim_id="sim-a",
        receiver_factory=Receiver,
        max_pending_commands=8,
        autostart=False,
    )
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)

    for index in range(8):
        assert session.send_command("reset_view")
        session.run_cycle(endpoint)
    assert session.snapshot.pending_commands == 8

    assert session.send_command("reset_view") == ""
    assert "backlog is full" in session.last_error
    assert session.snapshot.pending_commands == 8


def test_successful_command_result_releases_inflight_tracking() -> None:
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)

    command_id = session.send_command("reset_view")
    session.run_cycle(endpoint)
    command_message = [
        entry[2]
        for entry in endpoint.sent
        if entry[0] == "simulation_command"
    ][-1]
    assert session.snapshot.pending_commands == 1

    result = SimulationResultPayload(
        request_id=command_id,
        session_id="session-a",
        command="reset_view",
        ok=True,
        reason="reset",
    )
    endpoint.inbox.append(
        make_envelope(
            "simulation_result",
            "sim-a",
            target_id="ui-a",
            payload=result.to_payload(),
            lease_id="session-a",
            seq=3,
        )
    )
    session.run_cycle(endpoint)

    assert session.snapshot.pending_commands == 0
    assert command_message.message_id not in session._sent_messages


def test_adjacent_camera_deltas_are_summed_without_crossing_command_barriers() -> None:
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)

    session.send_command("orbit", {"dx": 0.2, "dy": -0.1})
    session.send_command("orbit", {"dx": 0.3, "dy": 0.4})
    session.send_command("reset_view")
    session.send_command("orbit", {"dx": -0.1, "dy": 0.2})
    session.run_cycle(endpoint)

    commands = [
        entry[1]["payload"]
        for entry in endpoint.sent
        if entry[0] == "simulation_command"
    ]
    assert [payload["command"] for payload in commands] == [
        "orbit",
        "reset_view",
        "orbit",
    ]
    assert commands[0]["arguments"]["dx"] == pytest.approx(0.5)
    assert commands[0]["arguments"]["dy"] == pytest.approx(0.3)
    assert commands[2]["arguments"] == {"dx": -0.1, "dy": 0.2}


def test_switch_closes_old_peers_and_opens_next_target_after_revocation() -> None:
    Receiver.created.clear()
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)
    old_receivers = list(Receiver.created)

    session.switch_target("sim-b")
    session.run_cycle(endpoint)
    close = [entry for entry in endpoint.sent if entry[0] == "close_simulation_session"]
    assert len(close) == 1
    assert all(receiver.closed for receiver in old_receivers)

    revoked = SimulationSessionRevokedPayload(
        session_id="session-a",
        sim_id="sim-a",
        reason="closed",
    )
    endpoint.inbox.append(
        make_envelope(
            "simulation_session_revoked",
            "sim-a",
            target_id="ui-a",
            payload=revoked.to_payload(),
            lease_id="session-a",
            seq=3,
        )
    )
    session.run_cycle(endpoint)

    opens = [entry for entry in endpoint.sent if entry[0] == "open_simulation_session"]
    assert len(opens) == 2
    assert opens[-1][1]["payload"]["sim_id"] == "sim-b"


def test_status_is_parsed_as_typed_simulation_state() -> None:
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)
    status = SimulationStatusPayload(
        epoch=3,
        paused=True,
        speed=0.5,
        debug_visible=False,
        sim_time_s=12.25,
    )
    endpoint.inbox.append(
        make_envelope(
            "simulation_status",
            "sim-a",
            target_id="ui-a",
            payload=status.to_payload(),
            seq=4,
        )
    )

    session.run_cycle(endpoint)

    assert session.status == status


def test_close_is_idempotent_without_starting_the_transport_thread() -> None:
    session = new_session()

    session.close()
    session.close()

    assert session.frame("observer") is None


def _open_command_session():
    endpoint = Endpoint()
    session = new_session()
    session.run_cycle(endpoint)
    request_id = endpoint.sent[0][1]["payload"]["request_id"]
    endpoint.inbox.append(opened(str(request_id)))
    session.run_cycle(endpoint)
    return session, endpoint


def test_command_submission_cannot_cross_session_change(monkeypatch) -> None:
    from elesim_protocol import SimulationCommandRequest

    session, endpoint = _open_command_session()
    parse = SimulationCommandRequest.from_payload

    def switch_during_validation(payload):
        request = parse(payload)
        session._clear_session()
        session._session_id = "session-b"
        return request

    monkeypatch.setattr(SimulationCommandRequest, "from_payload", switch_during_validation)
    assert session.send_command("reset_view") == ""
    assert session.snapshot.pending_commands == 0


def test_command_send_completion_cannot_restore_abandoned_tracking(monkeypatch) -> None:
    session, endpoint = _open_command_session()
    send = endpoint.send

    def clear_during_send(message_type, **kwargs):
        envelope = send(message_type, **kwargs)
        if message_type == "simulation_command":
            session._clear_session()
        return envelope

    monkeypatch.setattr(endpoint, "send", clear_during_send)
    assert session.send_command("reset_view")
    session._flush_commands(endpoint)
    assert session.snapshot.pending_commands == 0
    assert not session._sent_messages


def test_command_capacity_includes_send_in_progress(monkeypatch) -> None:
    session, endpoint = _open_command_session()
    session._commands.capacity = 8
    for _ in range(8):
        assert session.send_command("reset_view")
    send = endpoint.send
    rejected = []

    def enqueue_during_send(message_type, **kwargs):
        if message_type == "simulation_command":
            rejected.append(session.send_command("reset_view"))
        return send(message_type, **kwargs)

    monkeypatch.setattr(endpoint, "send", enqueue_during_send)
    session._flush_commands(endpoint)
    assert rejected == [""] * 8
    assert session.snapshot.pending_commands == 8


@pytest.mark.parametrize("age", [float("nan"), float("inf"), -1.0, "invalid", RuntimeError("decoder clock failed")])
def test_invalid_decoder_clock_is_not_live_and_retries_only_affected_stream(age) -> None:
    session, endpoint = _open_command_session()
    endpoint.inbox.extend([answer("observer"), answer("hand_eye_preview")])
    session.run_cycle(endpoint)
    observer = session.receiver("observer")

    def invalid_age():
        if isinstance(age, Exception):
            raise age
        return age

    observer.frame_age_s = invalid_age
    assert "observer" not in session.snapshot.connected_streams
    assert "hand_eye_preview" in session.snapshot.connected_streams
    session._check_stream_liveness()
    assert "observer" in session._stream_retry_at
    assert "hand_eye_preview" not in session._stream_retry_at
    assert "invalid decoder clock" in session.last_error


def test_ghost_tracks_ready_cancel_execute_and_new_sim_session():
    session = UiSimSession(ui_id="ghost-ui",sim_id="ghost-sim",autostart=False)
    preview = {"plan_id":"p", "positions":[[-.1,0,0,0],[-.11,.1,0,0]],
               "times_s":[0.,1.],"base":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
    ready = {"phase":"ready","preview":preview}
    session.sync_arm_ghost(ready);assert not session._commands
    session._session_id='s'
    session.sync_arm_ghost(ready)
    r=session._commands.take();assert r.command=='set_arm_ghost'
    assert r.arguments['preview']==preview
    session._commands.complete(r.request_id)
    session.sync_arm_ghost(ready);assert not session._commands
    session.sync_arm_ghost({"phase":"executing","preview":preview})
    r=session._commands.take();assert r.arguments['preview'] is None
    session._commands.complete(r.request_id)
    session.sync_arm_ghost(ready);r=session._commands.take();session._commands.complete(r.request_id)
    session._session_id='new'
    session.sync_arm_ghost(ready);assert session._commands.take().session_id=='new'
    session.close()


def test_reset_receipt_survives_display_commands_only_within_its_session():
    session=new_session()
    session._active_sim_id='sim-a'
    session._session_id='session-a'
    for seq,command in enumerate(('reset','reset_view'),1):
        result=SimulationResultPayload(request_id=str(seq),session_id='session-a',
                                       command=command,ok=True,reason='')
        session._handle_result(make_envelope('simulation_result','sim-a',target_id='ui-a',
                                             payload=result.to_payload(),lease_id='session-a',seq=seq))
    assert session.last_reset_result.request_id=='1'
    assert session.snapshot.last_result.request_id=='2'
    session._clear_session_locked()
    assert session.last_reset_result is None
