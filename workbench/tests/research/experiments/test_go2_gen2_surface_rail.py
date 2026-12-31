"""The new held-rail envelope is separate from the stage-two envelope."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_linear_load as previous
from workbench.research.experiments.go2_gen2_arm_table import joint_series
from workbench.research.experiments.go2_gen2_carry import commanded_path, validate
from workbench.research.experiments.go2_gen2_payload import compose_urdf
from workbench.research.experiments.go2_gen2_physics import trajectory
from workbench.research.experiments.go2_gen2_surface_rail import rail_certificate, rail_path, validate_rail


POSE = np.r_[-.002, np.deg2rad(-90.), np.deg2rad([-10.5, -169.5])/5]


@pytest.mark.parametrize("span,half", [(20,104), (20,125), (40,147), (60,180),
                                       (80,208), (100,232), (100,198)])
def test_stroke_limits_include_the_turnaround(span, half):
    q = rail_path(POSE, span, half)
    sweep = q[181:182 + 2*half]
    assert len(q) == 951 and np.array_equal(sweep, sweep[::-1])
    assert np.all(q[:182] == POSE) and np.all(q[181+2*half:] == POSE)
    assert np.all(q[:, 1:] == POSE[1:])
    assert np.min(q[:, 0]) == pytest.approx(-.002 - span*.001)
    _, v, a = joint_series(q)
    fraction = np.max(abs(v[:, 0]))/.149766
    assert .2 <= fraction <= .65 + 1.e-12
    assert np.max(abs(a[:, 0])) <= .1072885
    if half == 198:
        assert fraction == pytest.approx(.65)
        assert np.max(abs(a[:, 0])) == pytest.approx(.1066526535)


@pytest.mark.parametrize("span,half", [(19,120), (101,234), (20,103), (20,126),
                                       (100,231), (100,197), (100,199), (99,198),
                                       (float("nan"),198), (100,198.)])
def test_invalid_stroke(span, half):
    with pytest.raises(ValueError):
        rail_path(POSE, span, half)


def test_incomplete_clock_and_old_anchor_rejected():
    for opts in [dict(release=396), dict(settle=179), dict(tail=299)]:
        with pytest.raises(ValueError):
            rail_path(POSE, 100, 198, **opts)
    with pytest.raises(ValueError):
        rail_path([-.020, *POSE[1:]], 100, 198)
    with pytest.raises(ValueError):
        previous.rail_path(POSE, 100, 198)


@pytest.fixture(scope="module")
def upper():
    q, cert = rail_certificate(100, 198)
    rail = cert["rail"]
    probe = dict(rail["checks"], q=q[181:578].tolist(), half_ticks=198, axis=0,
                 trace_substeps=False, pulse_tick=None, point=None, arm="axis")
    c = dict(n=470, tail=300, gen2_first=True, arm_diagnostics=True, path="D2",
             gen2_surface=dict(normal=[1., 0.], offset_m=.5, before=.65, after=.95),
             dynamic=True, release_arm_servo=True, gen2_dynamic_support="carriage",
             gen2_probe=probe, domain="gen2-arm",
             gen2_carry=dict(static_pose=q[0].tolist(), certificate=cert))
    return q, json.loads(json.dumps(c, allow_nan=False))


def test_shifted_anchor_geometry_and_payload(upper):
    q, c = upper
    cert = c["gen2_carry"]["certificate"]
    assert cert["path_sha256"] == sha256(q.tobytes()).hexdigest()
    assert min(cert["clearance_margin_mm"]) > 0.
    assert max(np.abs(cert["contact_errors_mm"]).ravel()) <= 2.
    assert cert["rail"]["profile"] == "s_curve"
    assert cert["rail"]["speed_fraction"] == .65
    for item in ("pilot_direct", "pilot_tickwise", "sim_samples", "legacy_segment"):
        assert cert["rail"]["checks"][item]["accepted"] is True
    np.testing.assert_array_equal(validate_rail(c, trajectory(c)), q)
    _, report = compose_urdf("H", 1., approval=cert, path_sha256=cert["path_sha256"])
    assert report["payload"]["mass_kg"] == 1.
    assert compose_urdf("G", .5)[1]["payload"]["mass_kg"] == .5


def test_validator_rebuilds_profile_and_checks_all_guards(upper):
    _, c = upper
    samples = trajectory(c)
    for change in (dict(n=471), dict(dynamic=False), dict(gen2_surface=None),
                   dict(release_arm_servo=False), dict(gen2_walk_support="gravity")):
        with pytest.raises(ValueError):
            validate_rail(dict(c, **change), samples)
    for key, value in (("speed_fraction", .6), ("profile", "quintic"), ("peak_accel", .05)):
        corrupted = deepcopy(c)
        corrupted["gen2_carry"]["certificate"]["rail"][key] = value
        with pytest.raises(ValueError):
            validate_rail(corrupted, samples)
    for key in ("pilot_direct", "pilot_tickwise", "sim_samples", "legacy_segment"):
        corrupted = deepcopy(c)
        corrupted["gen2_carry"]["certificate"]["rail"]["checks"][key]["accepted"] = False
        corrupted["gen2_probe"][key]["accepted"] = False
        with pytest.raises(ValueError):
            validate_rail(corrupted, samples)
    bad = samples.copy()
    bad[33, 0] += 1.e-6
    with pytest.raises(ValueError):
        validate_rail(c, bad)


@pytest.mark.parametrize("mode,limit", [("G", .5), ("H", 1.)])
def test_transport_probe_cannot_widen_stage_two_or_train(upper, mode, limit):
    q, initial = upper
    cfg = initial["gen2_carry"]
    approval = cfg["certificate"]
    kwargs = dict(approval=approval, path_sha256=approval["path_sha256"]) if mode == "H" else {}
    _, report = compose_urdf(mode, limit, **kwargs)
    c = dict(initial, gen2_stage_three=True, gen2_stage_two=True, gen2_diagonal_catch=True,
             stratum="friction_load_arm", gen2_carry=dict(cfg, expected=report))
    np.testing.assert_array_equal(validate(c), q[0])
    np.testing.assert_array_equal(commanded_path(c), q)
    for key in ("gen2_stage_three", "gen2_stage_two", "gen2_diagonal_catch", "gen2_surface"):
        with pytest.raises(ValueError):
            validate({k:v for k,v in c.items() if k != key})
    for override in (dict(gen2_stage_three=1), dict(stratum="load_arm"), dict(path="D0"),
                     dict(gen2_surface=dict(c["gen2_surface"], before=.8, after=.8)),
                     dict(gen2_surface=dict(c["gen2_surface"], after=.96)),
                     dict(robust={}), dict(gen2_screen="base"), dict(train_block=0),
                     dict(training_limit=100), dict(ablate="off"), dict(switch=[]), dict(cmd=[0.]*3),
                     dict(events=[]), dict(mu=1.), dict(push={})):
        with pytest.raises(ValueError):
            validate(dict(c, **override))
    legacy = {k:v for k,v in c.items() if k not in ("gen2_surface", "gen2_stage_three")}
    with pytest.raises(ValueError):
        commanded_path(legacy)
    for mass in (True, 0., limit + .001):
        change = deepcopy(c)
        change["gen2_carry"]["expected"]["payload"]["mass_kg"] = mass
        with pytest.raises(ValueError, match="transport mode"):
            validate(change)
