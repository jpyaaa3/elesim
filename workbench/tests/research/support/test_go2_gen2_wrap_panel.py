"""Public 1 kg D100 panel construction, without policy inference or Sim."""
from collections import Counter
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_carry import commanded_path, common_plant
from workbench.research.experiments.go2_gen2_surface_roles import PANELS, _digest
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support import go2_gen2_surface_transport as source
from workbench.research.support import go2_gen2_wrap_panel as panel
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.tests.research.support.go2_gen2_phase_fixture import CERTIFICATE, expected_live_certificate


def test_same_commands_change_material_stroke_and_release():
    plans = panel.allocations()
    assert plans[:8] == source.allocations(3)
    assert plans[8:] == source.allocations(3, seed=2703892)

    def treatment(p):
        return source._material(p["drive"]["gen2_surface"])

    for group in (plans[:8], plans[8:]):
        assert tuple(p["key"] for p in group) == COMMANDS
        assert {(p["mode"], p["mass_kg"]) for p in group} == {("H", 1.)}
        assert {(p["span_mm"], p["half_ticks"]) for p in group} == set(source.STROKES)
        assert Counter((treatment(p), p["span_mm"] > 65) for p in group) == {
            (surface, long): 1 for surface in ("low", "high", "up", "down") for long in (True, False)}
    for old, new in zip(plans[:8], plans[8:], strict=True):
        assert treatment(old) != treatment(new)
        assert old["span_mm"] != new["span_mm"]
        assert old["drive"]["n"] != new["drive"]["n"]


@pytest.fixture(scope="module")
def rows():
    return json.loads(json.dumps(panel.materialize(), allow_nan=False))


def test_certified_rigid_wrap_on_the_same_plant(rows):
    assert len(rows) == len({c["name"] for c in rows}) == len({scene_id(c) for c in rows}) == 16
    plant = common_plant(rows)
    assert plant["expected"]["payload"]["mass_kg"] == 1.
    assert plant["expected"]["mode"] == "H"
    for i, (case, plan) in enumerate(zip(rows, panel.allocations(), strict=True)):
        prefix = "surface3-carry-3-" if i < 8 else "surface3-carry-3-2703892-"
        assert case["name"] == prefix + plan["key"]
        assert case["split"] == "surface_transport" and case["stratum"] == "friction_load_arm"
        assert case["scene"] == scene_id(case) and case["path"] == "D2"
        assert case["analysis_only"] is True and case["promote"] is False
        assert not {"switch", "cmd", "robust", "train_block", "gen2_screen", "ablate",
                    "correction", "gen2_surface_roles", "gen2_field_roles"}.intersection(case)
        assert all(case[k] == v for k, v in plan["drive"].items())
        cert = case["gen2_carry"]["certificate"]
        assert cert["diameter_mm"] == 100 and cert["height_m"] == .2
        assert cert["contact_links"] == ["node3", "gripper_base"]
        assert min(cert["clearance_margin_mm"]) > 0.
        assert np.max(np.abs(cert["contact_errors_mm"])) <= 2.
        q = commanded_path(case)
        np.testing.assert_allclose(np.ptp(q, axis=0), [plan["span_mm"]*.001, 0., 0., 0.])
        assert .20 <= np.max(np.abs(np.diff(q[:, 0]))) * 100 / .149766 <= .65 + 1.e-12
        assert np.all(q[181+2*plan["half_ticks"]:] == q[0])


def test_only_original_archive_can_be_replayed(rows, monkeypatch):
    # Use the historical Robot setup digest only in the archived test fixture.
    assert all(c["arm_certificate"] == expected_live_certificate() for c in rows)
    prior = [dict(c, arm_certificate=deepcopy(CERTIFICATE)) for c in rows[:8]]
    assert _digest([_digest(c) for c in prior]) == PANELS[3]

    def changed(index, *, seed):
        assert index == 3 and seed == panel.CHANGED_SEED
        return deepcopy(rows[8:])

    monkeypatch.setattr(source, "materialize", changed)
    old_ids = {scene_id(c) for c in prior}
    result = panel.materialize(prior=prior, exposed=old_ids)
    assert result[:8] == prior and result[8:] == rows[8:]
    result[0]["gen2_carry"]["certificate"]["contact_errors_mm"][0][0] = 3.
    with pytest.raises(ValueError, match="invalid held path"):
        common_plant(result)
    with pytest.raises(ValueError, match="previously exposed"):
        panel.materialize(prior=prior, exposed=old_ids | {scene_id(rows[8])})
    with pytest.raises(ValueError, match="original unexpanded"):
        panel.materialize(prior=[dict(prior[0], gen2_screen="base"), *prior[1:]])
    with pytest.raises(ValueError, match="original unexpanded"):
        panel.materialize(prior=[*prior[:7], dict(prior[7], n=prior[7]["n"]+1)])
