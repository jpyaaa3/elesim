from types import SimpleNamespace as NS

from elesim_ui.panels import live_visual_status as view


def test_marker_toggle_follows_sim_without_pilot_or_echo(monkeypatch):
    calls, seen = [], []
    clicks = iter([(True, False), (False, True), (True, True)])

    def checkbox(label, value):
        seen.append((label, value))
        return next(clicks)

    monkeypatch.setattr(view, "imgui", NS(checkbox=checkbox))
    monkeypatch.setattr(view, "_line", lambda *_: None)
    session = NS(status=None, send_command=lambda *args: calls.append(args))
    panel = NS(_host_state=None, _sim_view=NS(session=session))
    view._draw_sim_brief(panel)
    for state in (True, True, False):
        session.status = NS(debug_visible=state)
        view._draw_sim_brief(panel)
    assert seen == [("Debug markers##sim", v) for v in (True, True, False)]
    assert calls == [("set_debug_visible", {"visible": v}) for v in (False, True)]
