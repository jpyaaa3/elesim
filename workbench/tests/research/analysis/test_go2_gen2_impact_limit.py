"""Offline synthetic histories, never evidence of physical impact delivery."""
from dataclasses import asdict, replace
import json
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_impact_readback as readback
from workbench.research.analysis.go2_gen2_impact_limit import evaluate, plan
from workbench.research.analysis.go2_gen2_impact_timing import anchors, dry_overlap
from workbench.research.experiments.go2_gen2_impact import Impact
from workbench.research.experiments.go2_gen2_impact_credit import ImpactCredit


PULSE = Impact("housing", "slide", (.1, 0., 0.), 0, 5, 2., (0., .6, .8), (1., 0., 0.))
STAND = dict(body=np.array([0., 0., .3]), feet=np.zeros((4, 3)),
             joints=np.zeros(12), rpy=np.zeros(3))


def reference():
    case = dict(key="W", name="prior", n=350, tail=300, path="D2", split="open")
    rows = np.zeros((651, 59))
    rows[:, 0] = np.arange(651)
    rows[:, 1] = .008 * np.minimum(rows[:, 0], 350)
    rows[:, 44:56:3] = rows[:, 1:2]
    rows[:, 3] = .3
    rows[:350, 56] = .8
    rows[:201, 10:14] = [95, 0, 0, 105]
    rows[201:, 10:14] = [0, 65, 125, 0]
    rows[551:, 10:14] = 45.
    rows[551:, 9] = 1
    rows[0, 9] = 1
    trace = np.zeros((650, 39))
    trace[:351, 0] = .8
    costs = np.zeros((650, 4))
    costs[::2, 0] = .1
    writes = np.zeros((650, 19))
    writes[:, 0] = 1.
    return dict(case=json.dumps(case), timing=costs, write=writes, rows=rows,
                trace=trace, entry=370, stages=np.repeat(["cts", "zero", "transfer"],
                [350, 20, 281]), fault="")


def pair(event=PULSE, *, phase="transfer"):
    ref = reference()
    tick = plan(ref, event)["onsets"][phase]
    event = replace(event, start=tick)
    forces = event.forces(5)
    width = len(forces)
    torque = np.cross(event.point_local_m, forces)
    samples = np.repeat(np.column_stack((forces, torque))[:, None], 5, axis=1)
    commands = [dict(link=event.link, tick=tick+i, point_world_m=event.point_local_m,
                     com_world_m=[0., 0., 0.], force_world_n=f.tolist(),
                     torque_world_nm=torque[i].tolist()) for i, f in enumerate(forces)]
    motion = np.zeros((650, 3))
    motion[:, 0] = np.arange(650)
    rows = ref["rows"].copy()
    rows[tick+1:tick+width+50, 4] = 17.
    pose = np.array([0., 0., 0., 1., 0., 0., 0.])
    common = dict(ref, rows=rows, g2_motion=motion, g2_impact_pose=np.tile(pose, (width, 1)),
                  g2_onset_poses=pose[None, None], g2_origin=np.zeros((width, 3)),
                  g2_wrench=json.dumps(commands), g2_cleared=np.zeros((width, 6)),
                  links=["slide"], source=[], knee_z=[], arm_log=[])
    profile = dict(stage=5, events=[asdict(event)], trace_substeps=False)
    base = json.loads(ref["case"])
    plain = dict(base, name="plain", gen2_impacts=profile)
    trace = dict(base, name="trace", gen2_impacts=dict(profile, trace_substeps=True))
    return dict(reference=ref, stand=STAND, profile=profile,
                normal=dict(common, case=json.dumps(plain), g2_applied=samples[:, :1].copy()),
                trace=dict(common, case=json.dumps(trace), g2_applied=samples))


@pytest.fixture
def exposure():
    # Only substitute the mesh for the synthetic single link. Keep the
    # model pin, paired readback, link-point reconstruction and moment checks.
    with patch.object(readback, "Surface") as mesh:
        mesh.return_value.exposure.return_value = {"collision": "slide"}
        yield mesh.return_value.exposure


@pytest.mark.parametrize("impulse,requested,width,peak", [
    (.9, 5, 5, 27.81152949), (1.4, 5, 6, 35.), (2., 5, 8, 38.26834324),
    (2., 20, 20, 15.64344650)])
def test_effective_peak_impulse_and_recovery(impulse, requested, width, peak, exposure):
    event = replace(PULSE, impulse_ns=impulse, requested_ticks=requested)
    planned = plan(reference(), event)
    assert planned["effective_ticks"] == width
    assert planned["target_peak_n"] == pytest.approx(peak)
    assert planned["overlap"]["transfer"] and planned["overlap"]["brake"]
    trials = pair(event)
    result = evaluate(**trials)
    exposure.assert_called_once()
    delivered = result["delivery"]
    assert delivered["requested_ticks"] == requested and delivered["effective_ticks"] == width
    assert delivered["measured_peak_n"] == pytest.approx(peak)
    assert delivered["measured_impulse_ns"] == pytest.approx(impulse)
    at = planned["onsets"]["transfer"]
    deadline = at + width + 50
    assert delivered["start"] == at and delivered["recovery_end"] == deadline
    window, = result["timing"]["windows"]
    assert window["release"] == at + width and window["transfers"][0]["first"] == 201
    assert result["response"]["tilt_violation"] is None
    assert result["response"]["tilt_return_ms"] == 500
    assert not result["stop"]["violations"] and not result["tracking_issues"]
    windows = [(w["start"], w["end"]) for w in result["tracking"]["windows"]]
    assert (deadline, deadline+50) in windows
    assert not result["training"] and not result["promote"]
    trials["normal"]["rows"][deadline, 4] = 17.
    assert evaluate(**trials)["response"]["tilt_return_ms"] is None
    assert evaluate(**trials)["response"]["tilt_violation"] == deadline


def test_extended_pulse_moves_brake_anchor_and_end(exposure):
    ref = reference()
    assert anchors(ref, 350, stage=5, width=5)["brake"] == 352
    assert plan(ref, PULSE)["onsets"]["brake"] == 348
    result = evaluate(**pair(phase="brake"))
    window, = result["timing"]["windows"]
    assert window["release"] == 356 and window["active_ramp_ticks"] == 4
    assert result["response"]["recovery_end"] == 406
    assert len(result["tracking"]["windows"]) == 1


def test_reject_peak_even_with_exact_integrated_impulse(exposure):
    trials = pair()
    samples = trials["trace"]["g2_applied"]
    change = 2.*np.array(PULSE.direction_world)
    delta = np.r_[change, np.cross(PULSE.point_local_m, change)]
    samples[3, 1] += delta
    samples[3, 2] -= delta
    report, = readback.verify_pair(trials["trace"], trials["normal"])
    assert report["force_relative_error"] < 1.e-12 and report["moment_error_nms"] < 1.e-12
    with pytest.raises(ValueError, match="40 N"):
        evaluate(**trials)


@pytest.mark.parametrize("channel", ["impulse", "moment", "surface", "pair"])
def test_original_readback_checks_still_required(channel, exposure):
    trials = pair()
    samples = trials["trace"]["g2_applied"]
    if channel == "impulse":
        samples[:, 1:, :3] *= .988
    elif channel == "moment":
        samples[:, 1:, 3] += .1
    elif channel == "surface":
        exposure.side_effect = ValueError("surface rejected")
    else:
        trials["normal"]["g2_applied"][0, 0, 0] = 1.
    with pytest.raises(ValueError, match="substep|surface|unhooked"):
        evaluate(**trials)


def test_measured_tilt_return_uses_both_axes_and_last_rebound(exposure):
    trials = pair()
    rows = trials["normal"]["rows"]
    release = trials["profile"]["events"][0]["start"] + 8
    rows[release:release+52, 4:6] = 15.
    assert evaluate(**trials)["response"]["tilt_return_ms"] == 0
    rows[release+10, 5] = -15.1
    rows[release+21, 4] = 15.1
    rows[release+51, 5] = 15.1
    result = evaluate(**trials)["response"]
    assert result["tilt_return_ms"] == 220
    assert result["tilt_relapse_after_deadline"]
    assert result["tilt_violation"] == release+51


def test_no_implicit_stage_upgrade_or_training_credit():
    ref = reference()
    assert anchors(ref, 350) == anchors(ref, 350, width=12, stage=4)
    for stage, width in [(4, 9), (5, 4), (5, 21), (6, 8), (5., 5)]:
        with pytest.raises(ValueError, match="calibration"):
            anchors(ref, 350, stage=stage, width=width)
        with pytest.raises(ValueError, match="calibration"):
            dry_overlap(ref, 350, {}, stage=stage, width=width)
    with pytest.raises(ValueError, match="outside stage"):
        plan(ref, replace(PULSE, impulse_ns=2.01))
    trials = pair()
    profile = trials["profile"]
    case = json.loads(trials["trace"]["case"])
    with pytest.raises(ValueError, match="stage-four"):
        ImpactCredit.planned(case)
    for update in (dict(split="train"), dict(credit_version=4), dict(robust=dict(sigma=.12)),
                   dict(gen2_probe=dict(pulse_tick=10))):
        mixed = dict(ref, case=json.dumps(dict(json.loads(ref["case"]), **update)))
        with pytest.raises(ValueError, match="evaluation reference"):
            plan(mixed, PULSE)
    with pytest.raises(ValueError, match="evaluation reference"):
        plan(dict(ref, g2_applied=np.ones((5, 1, 6))), PULSE)
    profile["events"][0]["requested_ticks"] = 6
    with pytest.raises(ValueError, match="registered stage-five"):
        evaluate(**trials)
