"""M1 replay contracts. These tests require no server, archive or GPU."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_brake_screen import verdict
from workbench.research.analysis.go2_gen2_functional_stop import analyze
from workbench.research.support import go2_gen2_deadline_retention as retention


@pytest.fixture
def local(tmp_path, monkeypatch):
    """Small inert donors isolate pre-registration from arm compilation."""
    monkeypatch.setattr(retention.worker, "_targets", lambda _: None)
    monkeypatch.setattr(retention.worker.carry, "common_plant", lambda _: None)
    originals = {}
    for group, spec in retention.PANELS.items():
        rows = [dict(name=f"old-{i}", dynamic=True, key=k, split="A", path="D2",
                     scene=f"{group}-{i}", n=423+i, tail=300, gen2_probe={"q": [i]})
                for i, k in enumerate(list(retention.KEYS)*2)]
        path = tmp_path/spec.directory/"public.json"
        path.parent.mkdir()
        raw = json.dumps(rows).encode()
        path.write_bytes(raw)
        pin = retention.Panel(spec.directory, sha256(raw).hexdigest(), spec.initial,
                              tuple(map(retention.digest, rows)))
        monkeypatch.setitem(retention.PANELS, group, pin)
        originals[group] = rows
    return tmp_path, originals


def test_both_panels_recover_original_stage_and_unchanged_plan(local):
    folder, public = local
    panels = retention.panels(folder)
    assert list(panels) == ["retain250", "retain500"]
    for group, rows in panels.items():
        assert len(rows) == 16
        for slot, (row, donor) in enumerate(zip(rows, public[group], strict=True)):
            assert "robust" not in row and "gen2_surface" not in row and "mu" not in row
            assert row["split"] == "screen" and row["deadline_trial"]["group"] == group
            mounted = dict(row, boot=True, name="dr-"+row["name"], robust={}, ablate="off")
            assert retention.worker.original(mounted) == dict(donor, gen2_stage_two=True)
            assert retention._source(mounted) == (group, slot, donor)
            np.testing.assert_array_equal(commanded(mounted, row["n"]+300),
                                          commanded(donor, donor["n"]+300))


def test_public_alias_only_if_primary_missing_and_exact(local):
    folder, _ = local
    primary, alias = folder/"v2-panel849", folder/"v2-panel850"
    expected = retention.panels(folder)
    primary.rename(alias)
    assert retention.panels(folder) == expected
    primary.mkdir()
    (primary/"public.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="unapproved"):
        retention.panels(folder)
    (primary/"public.json").unlink()
    path = alias/"public.json"
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="unapproved"):
        retention.panels(folder)


@pytest.mark.parametrize("patch", [{"n": 424}, {"mu": 1.}, {"gen2_surface": {}},
                                   {"scene": "replaced"}, {"switch": [[351, [0, 0, 0]]]},
                                   {"gen2_stage_two": False}, {"split": "practical"}])
def test_rejects_post_expansion_edits(local, patch):
    row = retention.panels(local[0])["retain250"][0]
    with pytest.raises(ValueError):
        retention._source(dict(row, **patch))


def test_rejects_resigned_row_or_wrong_mass_slot(local):
    row = retention.panels(local[0])["retain250"][0]
    edit = deepcopy(row)
    edit["gen2_probe"]["q"] = [9]
    origin = retention.worker.original(row)
    edit["deadline_trial"]["donor"] = retention.worker_digest(dict(origin, gen2_probe={"q": [9]}))
    with pytest.raises(ValueError, match="different approved M1"):
        retention._source(edit)
    row["deadline_trial"]["group"] = "retain500"
    with pytest.raises(ValueError, match="different approved M1"):
        retention._source(row)


def test_mu_is_original_solver_readback_and_no_material_transition_allowed():
    z = dict(arm0=np.zeros(14), history0=np.zeros(237), stand=np.zeros(12),
             rows=np.zeros((1, 59)), mu=np.full(4, np.float32(.8)))
    assert len(retention._initial(z)) == 64
    with pytest.raises(ValueError, match="friction"):
        retention._initial(dict(z, mu=np.full(4, .7)))
    with pytest.raises(ValueError, match="terrain"):
        retention._initial(dict(z, surface_trace=np.zeros(0)))


def test_sensor_clock_includes_both_measured_position_and_velocity():
    z = dict(arm0=np.zeros(14), arm_dq0=np.ones(12), arm_measured=np.full((2, 12), 2.),
             arm_log=np.full((2, 1, 12), 3.))
    sensor = z["rl_sensors"] = np.array([[0, 0]+[0]*12+[1]*12, [1, 1]+[2]*12+[3]*12])
    retention._sensors(z, 2)
    for i in (0, 1):
        for j in (0, 1, 2, 14):
            changed = sensor.copy()
            changed[i, j] += 1
            with pytest.raises(ValueError, match="encoder"):
                retention._sensors(dict(z, rl_sensors=changed), 2)


def _motion(speed, precise=True):
    source = dict(n=423, key="W", tail=300, dynamic=True)
    r = np.zeros((724, 59))
    r[:, 0] = np.arange(724)
    r[:, 1] = np.minimum(r[:, 0], 423)*speed/100.
    r[:, 3] = .3
    r[:, 9] = 1
    r[1:424, 9] = 0
    r[:, 10:14] = 50
    r[1:424, 14] = speed
    r[:, 44:56:3] = r[:, 1:2]
    r[:, 56:] = commanded(source, 723)
    if not precise:
        r[424:, 20] = .10
        r[424:, 9] = 0
    z = dict(fault="", rows=r, write=np.zeros((723, 19)), source=np.zeros((723, 7)))
    z["write"][:, 0] = 1
    z["source"][:, 0] = 2
    stand = dict(body=np.array([0., 0., .3]), joints=np.zeros(12), feet=np.zeros((4, 3)),
                 rpy=np.zeros(3))
    stop = analyze(source, z, stand)
    raw = retention._physical(z, source, stand, stop)
    return raw, stop


def test_strict_stand_and_exposure_remain_separate_from_functional_success():
    raw, stop = _motion(.8, precise=False)
    assert raw["violations"] == [(624, "home100")]
    status = verdict(raw, stop, True)
    assert status["stable"] and status["stopped"] and status["success"]
    assert not status["precise"] and not status["official_motion_pass"]
    assert not verdict(raw, stop, False)["success"]


def test_random_profile_tracking_and_legacy_window():
    raw, stop = _motion(.68)
    assert (raw["windows"][0]["start"], raw["windows"][0]["end"]) == (150, 350)
    assert verdict(raw, stop, True)["official_motion_pass"]
    raw, stop = _motion(.67999)
    status = verdict(raw, stop, True)
    assert status["stable"] and status["precise"] and not status["success"]
    assert status["reasons"] == ["tracking"]

