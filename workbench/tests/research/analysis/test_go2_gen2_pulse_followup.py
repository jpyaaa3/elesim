"""Synthetic pulse records exercise the diagnostic only, never promotion."""
from dataclasses import asdict
import json
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_impact_readback as readback
from workbench.research.analysis import go2_gen2_pulse_followup as followup
from workbench.research.experiments.go2_gen2_impact import Impact


def _prior():
    actor = "dr226101"
    sha = followup.phase.WEIGHTS[actor]
    case = dict(name=actor+"-train3-carry-G-226101-0-WQ", key="WQ", gen2_screen=actor,
                robust=dict(mode="gen2", sha256=sha), n=514, tail=300,
                path="D2", dynamic=True, boot=True)
    n, ticks = case["n"], case["n"]+case["tail"]
    rows = np.zeros((ticks+1, 59))
    rows[:, 0] = np.arange(ticks+1)
    yaw = .008*np.minimum(rows[:, 0], n)
    mid = .5*(yaw[1:]+yaw[:-1])
    rows[1:n+1, 1:3] = .008*np.column_stack((np.cos(mid[:n]), np.sin(mid[:n]))).cumsum(0)
    rows[n+1:, 1:3] = rows[n, 1:3]
    rows[:, 3], rows[:, 6] = .3, np.rad2deg(yaw)
    rows[:, 44:56:3], rows[:, 45:56:3] = rows[:, 1:2], rows[:, 2:3]
    rows[:n, 56], rows[:n, 58] = .8, .8
    rows[0, 9:14] = rows[-100:, 9:14] = [1, 50, 50, 50, 50]
    rows[1:284, 10:14] = [95, 0, 0, 105]
    rows[284:-100, 10:14] = [0, 85, 125, 0]

    writes = np.zeros((ticks, 19))
    writes[:, 0] = 1
    target = np.zeros((ticks, 50))
    target[:, 0] = np.arange(ticks)
    feedback = np.zeros((ticks, 52))
    feedback[:, :3] = rows[:-1, 56:]
    trace = np.zeros((ticks, 39))
    trace[:, :3] = rows[:-1, 56:]
    times = np.zeros((ticks, 4))
    times[::2, 0] = .1
    return dict(case=json.dumps(case), fault="", rows=rows, write=writes, timing=times,
                trace=trace, entry=n+20, stages=np.repeat(["cts", "zero", "transfer"], [n, 20, 281]),
                prep=np.zeros(5), boundary=np.zeros(3), attempts=[], boot=True,
                source=np.tile([2, 0, -1, -1, -1, 0, 0], (ticks, 1)), rl_checkpoint=sha,
                robust_targets=target, robust_feedback=feedback, robust_phase=np.full(ticks, "walk"),
                arm_measured=np.arange(ticks)[:, None]*np.ones(12)*1e-4, arm_tracking_ok=True,
                arm_target=np.arange(ticks)[:, None]*np.ones(4)*1e-4, arm_log=[], knee_z=[],
                domain_force=np.empty((0, 4)), g2_applied=np.empty(0))


@pytest.fixture
def data(monkeypatch):
    prior = _prior()
    case = json.loads(prior["case"])
    event = Impact("body", "base", (-.1, .03, .02), 280, 10, .9, (0., 1., 0.), (0., 1., 0.))
    profile = dict(stage=4, trace_substeps=False, events=[asdict(event)])
    forces = event.forces(4)
    torque = np.cross(event.point_local_m, forces)
    samples = np.repeat(np.column_stack((forces, torque))[:, None], 5, axis=1)
    commands = [dict(link="base", tick=event.start+i, point_world_m=event.point_local_m,
                     com_world_m=[0., 0., 0.], force_world_n=f.tolist(),
                     torque_world_nm=torque[i].tolist()) for i, f in enumerate(forces)]
    pose = np.array([0., 0., 0., 1., 0., 0., 0.])
    rows = prior["rows"].copy()
    rows[281, 14] = .02
    rows[281:340, 4] = 17
    motion = np.ones((len(rows)-1, 3))
    motion[:, 0] = np.arange(len(motion))
    forced = dict(prior, rows=rows, links=["base"], g2_motion=motion, g2_wrench=json.dumps(commands),
                  g2_onset_poses=pose[None, None], g2_origin=np.zeros((len(forces), 3)),
                  g2_impact_pose=np.tile(pose, (len(forces), 1)), g2_cleared=np.zeros((len(forces), 6)))

    def replay(suffix, hooked):
        row = dict(case, name=case["name"]+suffix, gen2_replay=True,
                   gen2_impacts=dict(profile, trace_substeps=hooked))
        return dict(forced, case=json.dumps(row), g2_applied=samples if hooked else samples[:, :1].copy())

    # Substitute only the registered scene digest and synthetic body geometry.
    monkeypatch.setattr(followup.phase, "_source", lambda row: (226101, "WQ"))
    stand = dict(body=np.array([0., 0., .3]), feet=np.zeros((4, 3)), joints=np.zeros(12), rpy=np.zeros(3))
    with patch.object(readback, "Surface") as mesh:
        mesh.return_value.exposure.return_value = {"collision": "base"}
        yield dict(prior=prior, trace=replay("-trace", True), normal=replay("-plain", False),
                   stand=stand, profile=profile)


def test_measured_closure_and_paired_tracking(data):
    result = followup.evaluate(**data)
    json.dumps(result, allow_nan=False)
    assert not result["issues"] and not result["promote"] and not result["training"]
    assert result["delivery"]["measured_impulse_ns"] == pytest.approx(.9)
    assert result["issued_during_transfer"] and result["four_axes_followed"]
    assert result["response"]["tilt_return_ms"] == 500
    assert result["response"]["first_relapse_tick"] is None
    assert result["stop"]["strict"]["tail"] == 100
    for run in result["tracking"].values():
        assert [(x["start"], x["end"]) for x in run["windows"]] == [(150, 280), (340, 390)]
        assert run["post"]["ratios"] == pytest.approx([100., 100.])


def test_rebound_and_late_excess(data):
    rows = data["normal"]["rows"]
    rows[290:339, 4] = 0
    rows[340, 4] = rows[355, 4] = 15.1
    result = followup.evaluate(**data)
    assert result["response"]["tilt_return_ms"] is None
    assert result["response"]["first_relapse_tick"] == 355
    assert result["response"]["tilt_violation"] == 340
    assert "tilt" in result["issues"]


def test_motion_measured_from_positions_instead_of_reported_velocity(data):
    rows = data["normal"]["rows"]
    rows[340:391, 1:3] = rows[340, 1:3]
    rows[340:391, 14:16] = .8*np.column_stack((np.cos(np.deg2rad(rows[340:391, 6])),
                                             np.sin(np.deg2rad(rows[340:391, 6]))))
    rows[340:391, 19] = .8
    result = followup.evaluate(**data)
    assert "motion" in result["issues"]
    assert result["tracking"]["forced"]["post"]["ratios"] == pytest.approx([0., 100.])
    assert result["response"]["followup_peak_offset_mm"] > 390


def test_skipped_contact_and_lost_stand(data):
    rows = data["normal"]["rows"]
    rows[282:293, 10:14] = 0.
    rows[-1, 9:14] = [0, 95, 0, 0, 105]
    result = followup.evaluate(**data)
    assert {"support_loss", "missing_load_transfer", "functional_stop"} <= set(result["issues"])
    assert result["stop"]["strict"]["tail"] == 0
    assert result["tracking"]["forced"]["support"]["longest_loss_ms"] == 110


def test_single_lost_load_and_one_sample_late_transfer(data):
    rows = data["normal"]["rows"]
    rows[284:289, 10:14] = [95, 0, 0, 105]
    rows[390, 10:14] = 0
    result = followup.evaluate(**data)
    assert result["window"]["transfers"][0]["confirmed"] == 290
    assert not result["issued_during_transfer"]
    assert "support_loss" not in result["issues"]
    assert result["tracking"]["forced"]["support"]["loss_ticks"] == [390]
    assert not result["tracking"]["unforced"]["support"]["loss_ticks"]


def test_same_arm_targets_do_not_excuse_a_prior_measurement_difference(data):
    prior = data["prior"]
    prior["arm_measured"] = prior["arm_measured"].copy()
    prior["arm_measured"][279, 0] += .001
    with pytest.raises(ValueError, match="different arm"):
        followup.evaluate(**data)


@pytest.mark.parametrize("invalid", ["substep", "prefix", "writer", "short", "profile", "arm"])
def test_corruption_cannot_receive_recovery_credit(data, invalid):
    if invalid == "substep":
        data["trace"]["g2_applied"][:, 1, :] = 0
    elif invalid == "prefix":
        data["prior"]["rows"][280, 14] = .01
    elif invalid == "writer":
        data["trace"]["source"][290, 0] = 0
    elif invalid == "short":
        data["normal"]["rows"] = data["normal"]["rows"][:-1]
    elif invalid == "profile":
        data["profile"]["events"][0]["start"] = 281
    else:
        data["trace"]["arm_measured"] = data["trace"]["arm_measured"] + .01
    with pytest.raises(ValueError):
        followup.evaluate(**data)
