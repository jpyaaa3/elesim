"""Control Target routes Pilot commands independently of Camera View."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from elesim_ui import main


@pytest.mark.parametrize("role", ["robot", "sim", " SIM ", "ui", "pilot", "", "UNKNOWN"])
@pytest.mark.parametrize("camera", [True, False], ids=["webrtc", "no-webrtc"])
def test_control_target_routes_only_sim_and_robot_without_switching_camera(monkeypatch, role, camera):
    # Keep the real service proxy and the callback wired to ControlPanel.
    session = Mock()
    sim = Mock()
    monkeypatch.setattr(main, "UiPeerHub", Mock())
    monkeypatch.setattr(main, "ZedCameraPreview", Mock())
    monkeypatch.setattr(main, "OperatorSession", Mock(return_value=session))
    monkeypatch.setattr(main, "UiSimSession", Mock(return_value=sim))

    def panel(state, service, *, sim_session, endpoint_select, **options):
        assert sim_session is (sim if camera else None)
        return SimpleNamespace(run=lambda: endpoint_select("target-a", role))

    monkeypatch.setattr(main, "ControlPanel", panel)
    config = Path(__file__).resolve().parents[4] / "payload/config/ui/default.yaml"
    main._run(SimpleNamespace(config=config, pilot_id="", sim_id="", no_webrtc=not camera))

    if role in ("sim", "robot", " SIM "):
        session.submit.assert_called_once_with("service_call", "select_endpoint", "target-a")
    else:
        session.submit.assert_not_called()
    sim.switch_target.assert_not_called()
