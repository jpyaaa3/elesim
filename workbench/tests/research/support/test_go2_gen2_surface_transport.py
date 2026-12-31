"""Check public D2 transport inputs and certified geometry without simulation."""
from collections import Counter
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_carry import commanded_path, validate
from workbench.research.experiments.go2_gen2_payload import MODEL
from workbench.research.experiments.go2_gen2_surface_rail import rail_path
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from workbench.research.support import go2_gen2_surface_transport as plan
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.research.support.go2_gen2_surface_commands import case_for as drive_for


@pytest.mark.parametrize("seed", [plan.SEED, 91, 196])
def test_transport_balance_and_rail_clock(seed):
    maps = Counter()
    pose = np.r_[-.002, np.deg2rad(-90.), np.deg2rad([-10.5, -169.5])/5]
    for index, load in enumerate((("G", .375), ("H", .75), ("G", .50), ("H", 1.))):
        options = plan.allocations(index, seed=seed)
        assert options == plan.allocations(index, seed=seed)
        assert tuple(p["key"] for p in options) == COMMANDS
        assert {(p["mode"], p["mass_kg"]) for p in options} == {load}
        assert {p["span_mm"] for p in options} == {20, 32, 44, 56, 68, 80, 92, 100}
        categories = Counter()
        for p in options:
            drive, span, half = p["drive"], p["span_mm"], p["half_ticks"]
            assert drive == drive_for(seed=seed, split=plan.SPLIT, key=p["key"],
                                      stratum="friction_load_arm", index=index)
            assert drive["tail"] == 300 and 2*half < drive["n"]
            spec = drive["gen2_surface"]
            a, b = spec["before"], spec["after"]
            kind = ("up" if b > a else "down") if a != b else ("low" if a < .8 else "high")
            categories[kind, span > 65] += 1
            maps[kind, span] += 1
            q = rail_path(pose, span, half, release=drive["n"])
            np.testing.assert_allclose(np.ptp(q, axis=0), [span*.001, 0., 0., 0.])
            assert np.all(q[181+2*half:] == pose)
            speed = abs(np.diff(q[:, 0])).max()*100/.149766
            assert .20 <= speed <= .65 + 1.e-12
            if span == 100:
                assert half == 198 and speed == pytest.approx(.65)
        assert len(categories) == 8 and set(categories.values()) == {1}
    assert len(maps) == 32 and set(maps.values()) == {1}


def test_public_maximum_hug_is_bound_to_the_full_path():
    choice = next(p for p in plan.allocations(3) if p["span_mm"] == 100)
    c = json.loads(json.dumps(plan.case_for(3, choice["key"]), allow_nan=False))
    assert c["path"] == "D2" and c["stratum"] == "friction_load_arm"
    assert c["analysis_only"] and not c["promote"]
    assert not {"train_block", "robust", "ablate", "gen2_screen", "correction"}.intersection(c)
    for key in ("gen2_stage_two", "gen2_stage_three", "gen2_diagonal_catch", "arm_diagnostics",
                "gen2_first", "release_arm_servo", "dynamic"):
        assert c[key] is True
    assert c["scene"] == scene_id(c)
    plant = c["gen2_carry"]
    cert = plant["certificate"]
    np.testing.assert_array_equal(validate(c), plant["static_pose"])
    assert cert["path_sha256"] == sha256(commanded_path(c).tobytes()).hexdigest()
    assert cert["rail"]["profile"] == "s_curve"
    assert cert["rail"]["half_ticks"] == 198
    assert min(cert["clearance_margin_mm"]) > 0.
    assert plant["expected"]["mode"] == "H"

    def mass(raw):
        root = ET.fromstring(raw)
        return sum(float(e.get("value")) for e in root.findall("link/inertial/mass"))

    assert mass(plant["robot_xml"]) - mass(MODEL.read_bytes()) == pytest.approx(1.)
    with pytest.raises(ValueError):
        validate(dict(c, gen2_screen="base"))


@pytest.mark.parametrize("index", [True, -1, 4, 1.0])
def test_reject_unknown_transport_groups(index):
    with pytest.raises(ValueError, match="transport batch"):
        plan.allocations(index)


def test_reject_unknown_direction_before_geometry():
    with pytest.raises(ValueError, match="transport direction"):
        plan.case_for(0, "W")
