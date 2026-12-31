"""Synthetic stage-three inputs only, with no actor or development study."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_carry import common_plant, validate
from workbench.research.experiments.go2_gen2_grip_sweep import full_path
from workbench.research.experiments.go2_gen2_physics import trajectory
from workbench.research.experiments.go2_gen2_surface_rail import validate_rail
from workbench.research.support import go2_gen2_surface_field_arm as arm
from workbench.research.support.go2_gen2_stage_two_development import COMMANDS, scene_id
from workbench.research.support.go2_gen2_surface_development import drive


def inputs(index, seed=43, split="synthetic"):
    kwargs = dict(index=index, seed=seed, split=split)
    drives = tuple(drive(**kwargs, stratum="friction_load_arm", key=key) for key in COMMANDS)
    return drives, kwargs


@pytest.mark.parametrize("seed", [42, 205, 9823])
def test_deterministic_stroke_balance(seed):
    clocks = set()
    for index, load in enumerate((("G", .375), ("H", .75), ("G", .50), ("H", 1.))):
        drives, kwargs = inputs(index, seed)
        plans = arm.allocations(drives, **kwargs)
        assert plans == arm.allocations(drives, **kwargs)
        assert tuple(p["drive"] for p in plans) == drives
        assert {(p["mode"], p["mass_kg"]) for p in plans} == {load}
        assert all(2*p["half_ticks"]+1 <= p["drive"]["n"] for p in plans)
        if index % 2:
            assert {(p["span_mm"], p["half_ticks"]) for p in plans} == set(arm.transport.STROKES)
            continue
        clocks.update(p["half_ticks"] for p in plans)
        assert {p["stroke"] for p in plans} == set(arm.STROKES)
        by_map = {}
        for p in plans:
            material = arm.transport._material(p["drive"]["gen2_surface"])
            by_map.setdefault(material, []).append(p["stroke"])
            q = arm.sweep(p["half_ticks"], *p["stroke"])
            rates = arm.envelope(q)["speed_fraction"]
            assert len(rates) == 4 and .2 <= min(rates) <= max(rates) <= .65
        assert len(by_map) == 4
        for a, b in by_map.values():
            assert (a[0] < 65) != (b[0] < 65)
            assert a[1]*b[1] < 0
    assert len(clocks) == 2


def test_reject_mismatched_drive_or_unapproved_actor():
    drives, kwargs = inputs(0)
    for wrong in (drives[::-1], drives[:-1], (dict(drives[0], robust={}), *drives[1:])):
        with pytest.raises(ValueError, match="drive"):
            arm.materialize(wrong, **kwargs)
    with pytest.raises(ValueError, match="drive"):
        arm.materialize(drives, **dict(kwargs, split="changed"))
    with pytest.raises(ValueError, match="drive"):
        arm.materialize(drives, **dict(kwargs, index=1))


@pytest.fixture(scope="module")
def gripper():
    drives, kwargs = inputs(2)
    rows = arm.materialize(drives, **kwargs)
    return json.loads(json.dumps(rows, allow_nan=False))


def test_four_axes_use_verified_ticks_and_no_h_certificates(gripper):
    assert tuple(c["key"] for c in gripper) == COMMANDS
    assert len({c["scene"] for c in gripper}) == 8
    for c in gripper:
        assert c["scene"] == scene_id(c)
        assert c["name"] == "surface3-synthetic-carry-2-"+c["key"]
        assert c["gen2_surface_field"] and c["gen2_grip_sweep"] and c["analysis_only"]
        assert not c["promote"] and c["path"] == "D2"
        assert not {"train_block", "gen2_screen", "gen2_surface_roles", "robust"}.intersection(c)
        plant = c["gen2_carry"]
        assert plant["expected"]["mode"] == "G"
        assert plant["expected"]["payload"]["mass_kg"] == .5
        cert = plant["certificate"]
        assert "rail" not in cert
        q = trajectory(c)
        assert np.all(np.ptp(q, axis=0) > 0) and np.array_equal(q, q[::-1])
        assert c["gen2_probe"]["pilot_tickwise"]["accepted"]
        assert c["gen2_probe"]["legacy_segment"]["minimum_margin_m"] > 0.
        full = full_path(q, c["n"])
        assert cert["path_samples"] == c["n"]+481
        assert cert["path_sha256"] == sha256(full.tobytes()).hexdigest()
        np.testing.assert_array_equal(q, full[181:181+len(q)])
        # Public D2 sweep receipts cannot authorize a future development case.
        with pytest.raises(ValueError):
            validate(c)


def test_bad_tick_certificate_invalidates_batch(gripper, monkeypatch):
    drives, kwargs = inputs(2)
    checks = {c["key"]: deepcopy(c["gen2_probe"]) for c in gripper}
    def diagnose(half, **unused):
        return dict(dt=.01, assembly="zed-mini", half_ticks=half, paths=checks)

    monkeypatch.setattr(arm, "diagnose", diagnose)
    checks["WQ"]["pilot_tickwise"]["accepted"] = False
    with pytest.raises(ValueError, match="clearance"):
        arm.materialize(drives, **kwargs)
    checks["WQ"]["pilot_tickwise"]["accepted"] = True
    checks["WQ"]["body_floor_min_mm"][0] = 20.
    with pytest.raises(ValueError, match="clearance"):
        arm.materialize(drives, **kwargs)


def test_d100_holds_contacts_and_common_inertial_model():
    drives, kwargs = inputs(3)
    cases = arm.materialize(drives, **kwargs)
    assert tuple(c["key"] for c in cases) == COMMANDS
    # Only a complete role panel may be handed to the physical worker.
    with pytest.raises(ValueError):
        common_plant(cases)
    raw = deepcopy(cases)
    for row in raw:
        del row["gen2_surface_field"]
    plant = common_plant(raw)
    assert plant["expected"]["mode"] == "H" and plant["expected"]["payload"]["mass_kg"] == 1.
    assert {c["gen2_carry"]["certificate"]["rail"]["span_mm"] for c in cases} == {20,32,44,56,68,80,92,100}
    for case in cases:
        assert case["scene"] == scene_id(case)
        assert case["gen2_surface_field"] and "gen2_grip_sweep" not in case
        cert = case["gen2_carry"]["certificate"]
        assert cert["diameter_mm"] == 100
        assert np.max(np.abs(cert["contact_errors_mm"])) <= 2.
        assert min(cert["clearance_margin_mm"]) > 0.
        path = validate_rail(case, trajectory(case))
        assert np.all(np.ptp(path[:, 1:], axis=0) == 0)
        assert cert["path_sha256"] == sha256(path.tobytes()).hexdigest()
