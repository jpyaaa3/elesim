"""Synthetic physical clocks for the offline Go2 front-turn diagnostics."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_rear as rear


@pytest.fixture
def trace():
    a, end = 10, 54
    rows = np.zeros((end+1, 59))
    rows[:, 0] = np.arange(end+1)
    rows[:, 3] = .31
    rows[:a, 56:59] = [.8, 0., -.8]
    rows[:, 44:56] = [.2, .12, .02, .2, -.12, .02, -.2, .12, .02, -.2, -.12, .02]
    rows[:, 10:14] = [60., 70., 40., 30.]
    rows[a+7:a+35, 13] = 0.
    rows[a+28:a+34, 12] = 0.
    rows[a+36, 13] = 0.
    samples = np.zeros((end+1, 14+14))
    samples[:, 14:17] = rows[:, 1:4]
    samples[:, 17:20] = rows[:, 1:4]
    samples[:, 20] = 1.
    # A local 10 cm x offset on the second link rotates to +y.
    samples[:, [24, 27]] = np.sqrt(.5)
    reactions = np.zeros((end, 4, 3))
    reactions[:, :, 2] = rows[1:, 10:14]
    reactions[a-1, 3, 0] = 999.   # pre-release force must not enter the integral
    reactions[a:a+6, 3, 0] = 10.
    z = dict(held_samples=samples, held_ticks=rows[:, 0].astype(int),
             links=np.array(["base", "arm"]), g2_mass=np.array([3., 1.]),
             held_centers=np.array([[0., 0., 0.], [.1, 0., 0.]]),
             gen2_reaction=reactions, gen2_material=np.full((end, 4), .9),
             robust_phase=np.array(["walk"]*a+["decel"]*24+["transfer"]*10+["place_RR"]*10),
             entry=a+24, release_offset=0, fault="")
    return z, dict(n=a, tail=end-a), rows


def test_world_rotation_and_mass_center(trace):
    z, _, rows = trace
    np.testing.assert_allclose(rear.center(z, rows)[0], [0., .025, .31], atol=1.e-12)
    z["held_ticks"] += 1
    with pytest.raises(ValueError, match="clock"):
        rear.center(z, rows)


def test_front_edge_is_signed_requires_both_toes_and_uses_only_past_velocity(trace):
    z, _, rows = trace
    com = rear.center(z, rows)
    com[:5, 0] = .01*np.arange(5)
    com[5:, 0] = 2.
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    rows[6, 10] = 5.
    static, projected = rear.geometry(com, feet, rows[:, 10:14])
    assert np.isnan(projected[:3]).all()
    assert static[4] == pytest.approx(160.)
    assert projected[4] == pytest.approx(160.-1000.*np.sqrt(.31/9.81))
    assert static[5] < 0 and np.isnan([static[6], projected[6]]).all()
    # Rotate a scene: the signed distance cannot depend on world yaw.
    for points in (com, feet):
        points[..., :2] = points[..., [1, 0]]*[-1., 1.]
    np.testing.assert_allclose(rear.geometry(com, feet, rows[:, 10:14]), (static, projected))


def test_measurement_before_write_and_rr_contact_is_not_placement(trace):
    z, c, rows = trace
    a = c["n"]
    z["gen2_material"][a+23, 3] = .66
    result = rear.segment(z, c, rows, a, "WE", "terminal", True)
    assert result["entry"] == 24
    assert result["measurement24"]["force_n"] == [60., 70., 40., 0.]
    assert result["measurement24"]["mu"][3] == .66
    assert set(result["projected24_mm_by_velocity_window_ms"]) == {"10", "30", "50"}
    assert result["samples"]["24"] == result["measurement24"]
    assert result["first_low_both_from24"] == result["rl_lost_after24"] == 28
    assert result["placements"] == [(34, "RR")]
    assert result["first_rr_two_loaded"] == 37
    rr = result["foot_1_24"]["RR"]
    assert rr["first_unloaded"] == 7 and rr["support_ticks_1_24"] == 6
    assert rr["heading_xy_ns"] == [.6, 0.] and rr["vertical_ns"] == 1.8
    json.dumps(result, allow_nan=False)
    z["gen2_reaction"][a+23, 3, 2] = 1.
    with pytest.raises(ValueError, match="misaligned"):
        rear.segment(z, c, rows, a, "WE", "terminal")


def test_observed_pause_and_later_guard_are_separate(trace):
    z, c, rows = trace
    a = c["n"]
    rows = np.vstack([rows, np.repeat(rows[-1:], 240, axis=0)])
    rows[:, 0] = np.arange(len(rows))
    rows[a+220:a+230, 56:59] = [.8, 0., .8]
    assert list(rear.forward_stops(rows, a+230)) == [(a, "WE", "pause"), (a+230, "WQ", "terminal")]
    for key in ("gen2_material", "gen2_reaction", "robust_phase", "held_samples"):
        z[key] = np.concatenate((z[key], np.repeat(z[key][-1:], 240, axis=0)))
    z["held_ticks"] = rows[:, 0].astype(int)
    z["fault"] = "body_envelope"
    z["entry"] = a+230+24
    result = rear.segment(z, dict(n=a+230, tail=300), rows, a, "WE", "pause")
    assert result["fault"] == "" and result["end_age"] == 220
    assert result["release_offset"] is None and result["entry"] == 24


def test_guarded_prefix_keeps_measured_data_but_not_a_hypothetical_restart(trace):
    z, c, rows = trace
    z["fault"] = "body_envelope"
    result = rear.segment(z, dict(n=480, tail=300), rows, c["n"], "WE", "pause")
    assert result["fault"] == "body_envelope" and result["end_age"] == 44
    z["fault"] = ""
    with pytest.raises(ValueError, match="missing brake prefix"):
        rear.segment(z, dict(n=480, tail=300), rows, c["n"], "WE", "pause")


def test_matched_signs_count_once_and_cannot_be_pooled_across_scenes():
    row = dict(pair="226101/2", member=-1, scene="a", noise=41, release=474,
               direction="WE", kind="terminal", fault="",
               measurement24=dict(force_n=[60., 70., 40., 0.], projected_mm=36.))
    mate = dict(row, member=1, fault="body_envelope")
    summary = rear.summarize([row, mate])
    assert summary["pairs"] == summary["split"] == 1
    for key in ("guard", "no_guard"):
        assert summary["at24"][key]["rr_zero"] == 1
        assert summary["at24"][key]["both_low"] == 0
    for bad in ([row], [row, row], [row, dict(mate, scene="b")], [row, dict(mate, noise=42)]):
        with pytest.raises(ValueError, match="pair"):
            rear.summarize(bad)


def test_missing_seed_or_modified_receipt_is_not_a_smaller_pair(tmp_path):
    with pytest.raises(FileNotFoundError):
        rear.report(tmp_path, [226101])
    trials = tmp_path/("jobs-"+rear.GRIP[226101])/"optimized/work/trials"
    trials.mkdir(parents=True)
    (trials/"receipt.json").write_text(json.dumps(dict(accepted=True, files={})))
    with pytest.raises(ValueError, match="receipt"):
        rear.report(tmp_path)
