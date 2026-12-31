"""Drive the ordinary Sim Hug button with headless ImGui and the live UI DDS client.

Run in its own UI process. This records Pilot playback completion. The caller
must separately check the Sim contact and hold evaluation for the same plan.
"""
from __future__ import annotations

from contextlib import ExitStack
import time
from types import SimpleNamespace
from unittest.mock import patch


def _draw_hug(panel, *, click):
    import imgui
    from elesim_ui.panels.ik import draw_ik_panel

    context = imgui.create_context()
    try:
        # A fresh ImGui context has no saved header state from the click frame.
        panel._ik_header_init_open = False
        io = imgui.get_io()
        io.ini_file_name = None
        io.delta_time = 1 / 60
        io.display_size = 860, 780
        io.fonts.get_tex_data_as_rgba32()
        button, text = imgui.button, imgui.text
        centers = {}
        labels = []

        def record(label, *args, **kwargs):
            labels.append(label)
            return text(label, *args, **kwargs)

        def locate(label, *args, **kwargs):
            # Keep ImGui hit testing and the panel's own enabled checks.
            pressed = button(label, *args, **kwargs)
            a, b = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            centers[label] = ((a.x + b.x) / 2, (a.y + b.y) / 2)
            return pressed

        def draw():
            centers.clear()
            imgui.new_frame()
            imgui.set_next_window_position(0, 0)
            imgui.set_next_window_size(*io.display_size)
            imgui.begin("Grasp & Hug test")
            try:
                draw_ik_panel(panel)
            finally:
                imgui.end()
            imgui.render()

        with patch.object(imgui, "button", locate), patch.object(imgui, "text", record):
            draw()
            draw()
            assert "Hug" in centers and "Plan Hug" not in centers, centers
            if not click:
                return labels
            point = centers["Hug"]
            assert 0 < point[0] < io.display_size.x and 0 < point[1] < io.display_size.y
            io.mouse_pos = point
            io.mouse_down[0] = True
            draw()
            io.mouse_down[0] = False
            draw()
        action = getattr(panel, "_curobo_action", {})
        assert action.get("name") == "start_manual_hug", action
        return point, action
    finally:
        imgui.destroy_context(context)


def run_hug_ui(settings, *, ui_id, pilot_id, target_xyz, timeout_s=180.):
    """Send target XYZ through the panel state and press the 100 mm Sim button once."""
    from elesim_protocol import decode_value
    from elesim_ui.operator import RemoteControlService, RemotePanelState
    from elesim_ui.operator_session import OperatorSession
    from elesim_ui.peer_runtime import UiPeerChannel, UiPeerHub

    xyz = list(map(float, target_xyz))
    deadline = time.monotonic() + timeout_s
    requests, replies, phases = [], [], []

    class RecordedChannel(UiPeerChannel):
        def send(self, message_type, **kwargs):
            envelope = super().send(message_type, **kwargs)
            if message_type == "operator_intent" and kwargs["payload"]["name"] == "start_manual_hug":
                requests.append(kwargs["payload"])
            return envelope

        def receive(self, timeout_ms=0):
            for message in super().receive(timeout_ms):
                if (requests and message.message_type == "operator_result"
                        and message.source_id == pilot_id
                        and message.payload.get("request_id") == requests[0]["request_id"]):
                    replies.append(message.payload)
                yield message

    with ExitStack() as stack:
        hub = UiPeerHub(endpoint_id=ui_id, settings=settings)
        stack.callback(hub.close)
        session = OperatorSession(ui_id=ui_id, pilot_id=pilot_id, peer=RecordedChannel(hub, "operator"))
        stack.callback(session.close)
        state = RemotePanelState(session)
        service = RemoteControlService(session, state)
        panel = SimpleNamespace(state=state, service=service, _ik_header_init_open=False)
        target_request = None
        action = None
        status = {}
        while time.monotonic() < deadline:
            service.poll()
            live = session.status
            status = session.service_value("arm_trajectory", {}) or {}
            if action and action["error"]:
                raise RuntimeError(action["error"])
            if live.pilot_online and live.last_snapshot_age_s <= .35 and status:
                if status.get("robot_hug_target") or status.get("hug_demo"):
                    raise RuntimeError("Expected an ordinary Sim Hug target")
                phase = status.get("phase")
                if not phases or phase != phases[-1]:
                    phases.append(phase)
                if phase in ("failed", "cancelled"):
                    raise RuntimeError(f"Hug {phase}: {status}")
                if action is None and status.get("can_hug") and phase == "idle":
                    if target_request is None:
                        target_request = state.set_target(*xyz)
                    elif [state.target_x, state.target_y, state.target_z] == xyz:
                        point, action = _draw_hug(panel, click=True)
                elif action and not action["pending"] and phase == "completed":
                    assert len(requests) == 1 and len(replies) == 1, (requests, replies)
                    request, reply = requests[0], replies[0]
                    assert request["request_id"] == action["request_id"] and reply["ok"]
                    assert request["args"] == [xyz, 100] and request["kwargs"] == {}, request
                    ack = decode_value(reply["result"])
                    assert ack["diameter_mm"] == status["hug_diameter_mm"] == 100
                    assert ack["plan_id"] and status["waypoint"] == 2205 and status["waypoints"] == 2206
                    labels = _draw_hug(panel, click=False)
                    return dict(request=request, ack=ack, status=status, phases=phases, click_xy=point,
                                rendered_summary=next((line for line in labels if "Sim hold" in line), ""))
            time.sleep(.01)
        raise TimeoutError(f"Sim Hug did not complete: {session.status}, {status}, {phases}")
