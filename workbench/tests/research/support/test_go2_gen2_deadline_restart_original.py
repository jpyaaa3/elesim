from workbench.research.support import go2_gen2_deadline_contact_probe as probe
from workbench.research.support import go2_gen2_deadline_panels as panels


def test_restart_original_without_overlay(monkeypatch, tmp_path):
    rows = {str(i): {"scene": str(i)} for i in range(8)}
    monkeypatch.setattr(probe, "restart", lambda base: rows)
    study = "baseline-restart"
    assert study in panels.RESTART_STUDIES
    assert panels.PANEL_SETS[study] == ("restart",)
    assert panels.inputs(tmp_path, study) == {"restart": list(rows.values())}
    assert panels.carrier(tmp_path, study) is None
