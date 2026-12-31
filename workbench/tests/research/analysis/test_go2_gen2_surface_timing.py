"""Independently construct pre-step material, post-step reactions and body motion."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_surface import exposure
from workbench.research.analysis.go2_gen2_surface_timing import timing


def record(axis=0, at=81, *, boundary=True, stop=None):
    n, tail = 168, 300
    steps = n + tail if stop is None else stop
    initial = np.array([0., -.35, -.8] if axis == 1 else [.8, 0., .8])
    target = initial.copy()
    cmd = np.zeros((steps+1, 3))
    cmd[:n] = initial
    plan = dict(key="DE" if axis == 1 else "WQ", path="D2", n=n, tail=tail,
                gen2_surface=dict(normal=[1., 0.], offset_m=.2,
                                  before=.65, after=.95 if boundary else .65))
    if axis is not None:
        target[axis] *= -1
        plan["switch"] = [[at, target.tolist()]]
        cmd[at:n] = target
    rows = np.zeros((steps+1, 59))
    rows[:, 0] = np.arange(steps+1)
    rows[:, 56:] = cmd
    # The first reversed displacement is step 84. Heading crosses the
    # +/-180 degree seam shortly before the switch. Integrate in body axes.
    v = np.tile(initial, (steps, 1))
    v[84:] = target
    yaw = np.r_[0., np.cumsum(v[:, 2]*.01)] + np.pi - .61
    rows[:, 6] = (np.rad2deg(yaw)+180) % 360-180
    mid = .5*(yaw[1:]+yaw[:-1])
    xy = (v[:, 0]+1j*v[:, 1])*np.exp(1j*mid)
    rows[1:, 1:3] = np.cumsum(np.column_stack([xy.real, xy.imag])*.01, axis=0)
    rows[:, 10:14] = [18., 30., 25., 43.]
    # FL crosses mid-swing and stays unloaded through step 82, FR loaded
    # at both endpoints, RR changes material only after the stop request.
    rows[80:, 44] = .2
    rows[81:, 47] = .25
    rows[n:, 53] = .21
    rows[79:84, 10] = 5.
    force = np.zeros((steps, 4, 3))
    force[:, :, 2] = rows[1:, 10:14]
    material = np.full((steps, 4), .65)
    if boundary:
        material[80:, 0] = material[81:, 1] = material[n:, 3] = .95
    trace, costs, writes = np.zeros((steps, 39)), np.zeros((steps, 4)), np.zeros((steps, 19))
    trace[:, :3] = cmd[:-1]*1.1
    costs[:n:2, 0] = .0001
    writes[:, 0] = 1.
    return dict(case=json.dumps(dict(plan, boot=True)), rows=rows, write=writes, trace=trace,
                timing=costs, fault="" if stop is None else "lost_support", mu=np.full(4, .8),
                gen2_material=material, gen2_reaction=force), plan


def test_material_and_load_clocks_include_airborne_changes_and_release_separately():
    z, case = record()
    result = timing(z, case)
    json.dumps(result, allow_nan=False)
    assert result["ground"] == exposure(z, case)
    assert result["analysis_only"] and not result["promote"]
    fl, fr, rr = result["crossings"]
    assert [c["foot"] for c in (fl, fr, rr)] == ["FL", "FR", "RR"]
    assert fl["tick"] == 80 and fl["signed_distance_m"] == [-.2, 0.]
    assert fl["mu"] == [.65, .95] and fl["from_switch_ms"] == -10
    assert fl["before"] == dict(step=77, tick=78, delay_ms=-20, mu=.65, normal_n=18.)
    assert fl["after"] == dict(step=83, tick=84, delay_ms=40, mu=.95, normal_n=18.)
    assert fl["unloaded_ticks"] == 5
    assert fr["before"]["tick"] == 81 and fr["after"]["tick"] == 82
    assert fr["unloaded_ticks"] == fr["from_switch_ms"] == 0
    assert rr["tick"] == 168 and not rr["active"]
    assert [(e["foot"], e["from_switch_ms"]) for e in result["transitions"]] == [
        ("FR", 10), ("FL", 30)]
    loads = result["reverse"]["feet"]["FL"]
    assert loads["before"]["delay_ms"] == -30 and loads["after"]["delay_ms"] == 30


def test_dry_recrossing_keeps_one_loaded_transfer_and_no_phantom_load():
    z, case = record(axis=None)
    z["rows"][81, 44] = 0.
    z["gen2_material"][81, 0] = .65
    report = timing(z, case)
    assert report["reverse"] is None
    fl = [e for e in report["crossings"] if e["foot"] == "FL"]
    assert all(c["from_switch_ms"] is None for c in fl)
    assert fl[0]["after"] is None and fl[1]["before"] is fl[1]["after"] is None
    assert fl[2]["before"] is None and fl[2]["after"]["tick"] == 84
    transfer, = [e for e in report["transitions"] if e["foot"] == "FL"]
    assert transfer["material_ticks"] == [80, 81, 82] and transfer["unloaded_ticks"] == 5


@pytest.mark.parametrize("axis,name", list(enumerate(("vx", "vy", "yaw"))))
@pytest.mark.parametrize("at", [80, 81])
def test_body_frame_change_after_fresh_cts(axis, name, at):
    z, case = record(axis, at, boundary=False)
    result = timing(z, case)
    assert result["crossings"] == result["transitions"] == []
    rev = result["reverse"]
    assert rev["axis"] == name and rev["command_observed"]
    assert rev["switch_tick"] == at and rev["dispatch_tick"] == at+at%2
    assert rev["dispatch_ms"] == 10*(at%2)
    assert rev["response"]["step"] == 84 and rev["response_tick"] == 85
    assert rev["latency_ms"] == (85-at)*10
    assert rev["from_dispatch_ms"] == (85-rev["dispatch_tick"])*10
    assert rev["new_sign_steps"] == [[84, 168]]
    assert rev["before_window"]["mean"] == pytest.approx(rev["command_before"])
    assert rev["after_window"]["mean"] == pytest.approx(rev["command_after"])


@pytest.mark.parametrize("stop", [0, 80, 81, 82, 83, 84, 85])
def test_fault_last_command_row_is_not_a_completed_step(stop):
    result = timing(*record(stop=stop))
    assert result["ground"]["fault"] and not result["ground"]["complete"]
    rev = result["reverse"]
    assert rev["command_observed"] == (stop > 81)
    assert rev["dispatch_tick"] == (82 if stop > 82 else None)
    assert rev["response_tick"] == (85 if stop > 84 else None)
    assert rev["after_window"] is None
    if stop <= 81:
        assert all(item["from_switch_ms"] is None for item in result["crossings"])


def test_preexisting_sign_and_post_release_motion_do_not_count_as_reversal():
    z, case = record()
    z["rows"][81:, 1:3] = z["rows"][80, 1:3] - (
        z["rows"][81:, 1:3] - z["rows"][80, 1:3])
    assert timing(z, case)["reverse"]["response_tick"] is None
    z, case = record()
    z["rows"][84:169, 1:3] = z["rows"][84, 1:3]
    rev = timing(z, case)["reverse"]
    assert rev["dispatch_tick"] == 82 and rev["response_tick"] is rev["latency_ms"] is None
    assert rev["new_sign_steps"] == []


def test_command_did_not_reach_cts_despite_measured_sign_change():
    z, case = record()
    z["trace"][81:168, :3] = z["trace"][80, :3]
    rev = timing(z, case)["reverse"]
    assert rev["command_observed"] and rev["dispatch_tick"] is None
    assert rev["first_new_sign"]["tick"] == 85 and rev["response_tick"] is None


@pytest.mark.parametrize("damage", ["clock", "command", "load", "missing", "nan", "motor"])
def test_sensor_or_command_corruption_is_invalid_evidence(damage):
    z, case = record()
    if damage == "clock":
        z["timing"][81, 0] = .0001
    elif damage == "command":
        z["rows"][81, 56] = .8
    elif damage == "load":
        z["rows"][83, 10] = 18.
    elif damage == "missing":
        del z["trace"]
    elif damage == "nan":
        z["rows"][81, 6] = np.nan
    elif damage == "motor":
        z["write"][82, 0] = 0.
    with pytest.raises(ValueError):
        timing(z, case)


def test_stage_four_split_uses_world_side_and_restores_material_on_return():
    from workbench.research.analysis.go2_gen2_surface import _trace
    z, case = record()
    case.update(gen2_stage_four=True, gen2_surface=dict(
        normal=[0., 1.], offset_m=0., before=.50, after=1.05))
    z["case"] = json.dumps(case)
    z["rows"][:, 45:56:3] = [.12, -.12, .12, -.12]
    z["rows"][70:95, 45] = -.02
    z["gen2_material"][:] = [1.05, .5, 1.05, .5]
    z["gen2_material"][70:95, 0] = .5
    trace = _trace(z, case)
    assert list(trace.material[[69, 70, 94, 95], 0]) == [1.05, .5, .5, 1.05]
    with pytest.raises(ValueError, match="stage mismatch"):
        _trace(z, dict(case, gen2_stage_four=False))
    z["gen2_material"][95, 0] = .5
    with pytest.raises(ValueError, match="wrong world material"):
        _trace(z, case)


def test_split_observation_requires_loaded_sides_and_active_force_difference():
    from copy import deepcopy
    from workbench.research.analysis.go2_gen2_surface import compare
    z, c = record(axis=None)
    c.update(gen2_stage_four=True, gen2_surface=dict(
        normal=[0., 1.], offset_m=0., before=.50, after=1.05))
    z["case"] = json.dumps(c)
    z["rows"][:, 45:56:3] = [.12, -.12, .12, -.12]
    z["gen2_material"][:] = [1.05, .5, 1.05, .5]
    control = deepcopy(z)
    control["case"] = json.dumps(dict(c,gen2_surface=dict(c["gen2_surface"],after=.50)))
    control["gen2_material"][:] = .5
    hit = exposure(z, c)
    assert hit["reached"] and not hit["transitioned_feet"]
    assert hit["split"]["simultaneous_ticks"] == c["n"]
    z["gen2_reaction"][c["n"]:, 0, 0] = 1.
    assert not compare(z, control, deepcopy(control))["response_observed"]
    z["gen2_reaction"][0, 0, 0] = 1.
    assert compare(z, control, deepcopy(control))["response_observed"]
    for k in range(c["n"]):
        pair = [0,2] if k % 2 else [1,3]
        z["gen2_reaction"][k, pair, 2] = z["rows"][k+1, np.array(pair)+10] = 0.
    assert not exposure(z, c)["reached"]
    assert not compare(z, control, deepcopy(control))["response_observed"]
