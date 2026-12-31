"""No simulator, archived policies or workstation required."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_pairs as p


def _manifest(batch):
    old = dict(executor=dict(gpu_uuid="board", roles={"sim":{"image_id":"sim"}}),
               inputs=dict(cases={".":{"sha256":"plan"}}, model={"physical":{}},
                           research={"go2_compound_trial.py":{"sha256":"old"}, "ctrl":{"sha256":"v10"}}))
    new = deepcopy(old)
    kind = p.method(batch)
    source, pin = p.MODULES[kind]
    new["inputs"]["research"].update({
        Path(source.__file__).name: {"sha256":pin},
        "go2_compound_trial.py":{"sha256":p.TRIAL["fore" if kind == "fore" else batch[1:]]}})
    return old, new


@pytest.mark.parametrize("batch", p.BEFORE)
def test_only_registered_overlay_allowed(batch):
    a,b = _manifest(batch)
    p._same_inputs(batch, a,b)
    for field in ("cases","model","research"):
        changed = deepcopy(b)
        changed["inputs"][field]["extra"] = {}
        with pytest.raises(ValueError):
            p._same_inputs(batch,a,changed)
    b["executor"]["gpu_uuid"] = "different"
    with pytest.raises(ValueError, match="GPU"):
        p._same_inputs(batch,a,b)


def test_partial_archive_does_not_start_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(p.judge, "cohort", lambda *_: pytest.fail("must check inventory first"))
    with pytest.raises(ValueError, match="incomplete 128-case"):
        p.report(tmp_path)


def _records():
    result = {}
    for batch in p.BEFORE:
        for seed in p.public.WEIGHTS:
            for key in p.public.KEYS:
                name = f"{batch}-{seed}-{key}"
                before = dict.fromkeys(p.FIELDS,True)
                before.update(fault="", sha256=name, baseline_guard=dict(nonzero_samples=0),
                              violations=[])
                after = dict(before, sha256=name+"-new", application=dict(requests=0, delivered=0))
                result[name] = dict(batch=batch, key=key, role=seed, scene=f"{batch}-{key}",
                                    method=p.method(batch), family=batch[1:], category="direction_control",
                                    before=before, after=after, attributable=False,
                                    prefix=dict(identical=True,clean=True), delta=dict.fromkeys(p.FIELDS,0))
    return result


@pytest.mark.parametrize("case", ("missing","duplicate","reused","wrong_seed","scene"))
def test_requires_all_128_disjoint_pairs(case):
    rows = list(_records().values())
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows[-1] = rows[0]
    elif case == "reused":
        rows[1]["after"]["sha256"] = rows[0]["before"]["sha256"]
    elif case == "wrong_seed":
        rows[0]["role"] = "dr226103"
    else:
        rows[0]["scene"] = rows[1]["scene"]
    with pytest.raises(ValueError):
        p._coverage(rows)


def test_same_net_count_does_not_hide_regression():
    records = _records()
    a,b = list(records.values())[:2]
    a["before"]["fault"] = b["after"]["fault"] = "body_envelope"
    a["before"]["violations"] = [{"reason":"tilt"}]
    b["after"]["violations"] = [{"reason":"arm_not_reached"}]
    for key in ("balance","passed","fault_free"):
        a["before"][key] = b["after"][key] = False
        a["delta"][key], b["delta"][key] = 1, -1
    summary = p._summary(records,True)
    total = summary["total"]
    assert total["trials"] == 128 and total["faults"] == {"body_envelope":1}
    assert total["before"]["passed"] == total["after"]["passed"] == 127
    assert total["improved"]["passed"] == total["regressed"]["passed"] == 1
    assert total["resolved"] == {"tilt":1} and total["introduced"] == {"arm_not_reached":1}
    assert summary["by_seed"]["dr226101"]["gload"]["improved"]["balance"] == 1
    assert summary["role"]["dr226102"]["regressed"]["passed"] == 0
    assert summary["method"]["lateral"]["trials"] == 64


def test_initial_release_and_pause_are_owned_by_last_motion():
    case = dict(deadline_public="habrupt", key="SQ", n=560, cmd=[.8,0.,.8],
                switch=[[160,[0.,0.,0.]],[380,[-.8,0.,.8]]])
    assert p._scheduled(case) == [160]
    assert p._scheduled(dict(case,cmd=[-.8,0.,.8],switch=[[160,[0.,0.,0.]],[380,[.8,0.,.8]]])) == [560]
    assert p._scheduled(dict(deadline_public="ghit",n=450,key="DE")) == [450]
    assert p._scheduled(dict(deadline_public="hfloor",n=450,key="WE")) == []


def test_empty_and_saturated_corrections_are_not_activations():
    z = dict(write=np.zeros((8,19)), robust_targets=np.zeros((8,50)), rows=np.zeros((9,59)))
    empty = p._motor("fore", z, np.empty((0,20)))
    assert empty["first_write"] is None and not empty["delivered_ticks"]
    assert p._control([],0,0,0,8) == "direction_control"
    assert p._control([4],0,0,0,3) == "unreached"
    assert p._control([4],0,0,0,8) == "no_eligible_sample"
    assert p._control([4],3,0,0,8) == "zero_control"
    z["write"][5,7:] = 23.5
    z["robust_targets"][5,38:] = 2.
    trace = np.zeros((2,20))
    trace[:,0] = [5,6]
    trace[0,-1] = .02
    stats = p._motor("fore",z,trace)
    assert stats["requests"] == 1 and not stats["delivered"] and stats["first_write"] is None
    assert p._control([4],2,1,0,8) == "request_only"
    trace[1,-1] = .01
    stats = p._motor("fore",z,trace)
    assert stats["first_write"] == 6 and stats["peak_output"] == pytest.approx(.2)
    assert p._control([4],2,2,1,8) == "active"
    trace[0,0] = 6
    with pytest.raises(ValueError, match="time"):
        p._motor("fore",z,trace)


def test_lateral_positions_require_the_actual_written_target():
    z = dict(write=np.zeros((7,19)), robust_targets=np.zeros((7,50)))
    trace = np.zeros((1,34))
    trace[0,0], trace[0,-2] = 5,.014
    with pytest.raises(ValueError, match="mode"):
        p._motor("lateral",z,trace)
    z["write"][5,1] = 1.
    z["robust_targets"][5,-2] = .014
    with pytest.raises(AssertionError):
        p._motor("lateral",z,trace)
    z["write"][5,-2] = .014
    stats = p._motor("lateral",z,trace)
    assert stats["first_write"] == 5 and stats["peak_output"] == pytest.approx(.014)


def test_open_loop_physics_changes_only_after_first_intervention():
    before = {k:np.zeros((6,50)) for k in
              ("rows","robust_targets","rl_sensors","gen2_material","arm_measured","write")}
    before["robust_phase"] = np.full(6,"walk")
    after = deepcopy(before)
    inactive = dict(first_request=None, first_write=None)
    assert p._prefix(before,after,inactive)["identical"]
    active = dict(first_request=3,first_write=3)
    after["write"][3,7] = after["robust_targets"][3,26] = .1
    after["rows"][4,5] = .2
    assert p._prefix(before,after,active)["clean"]
    assert not p._prefix(before,after,inactive)["clean"]
    after["rows"][3,5] = .2
    assert p._prefix(before,after,active)["diverged_early"] == ["rows"]
    assert p._first_difference(np.zeros(3),np.zeros(4)) == 3


def _fore_trace():
    from workbench.tests.research.support.test_go2_gen2_deadline_braking import brake_sample

    state = brake_sample()
    r = np.zeros((27, 59))
    r[:, 1:4] = state.pos
    r[:, 4:7] = np.rad2deg(state.rpy)
    r[:, 10:14] = state.loads
    r[:, 14:17] = state.world_velocity
    r[:, 17:20] = state.omega
    r[:, 20:32] = state.q
    r[:, 44:56] = state.feet.ravel()
    r[:2, 56:] = [.8,0.,.8]
    phase = np.asarray(["walk"]*2+["decel"]*24)
    log = np.zeros((13,59))
    log[:, 0] = np.arange(0,26,2)
    obs = np.column_stack((r[:-1, 56:], np.deg2rad(r[:-1, 4:7]), r[:-1, 14:20],
                           r[:-1, 10:14], r[:-1, 20:56]))
    z = dict(rows=r, robust_targets=np.zeros((26, 50)), robust_phase=phase, roll_log=log,
             robust_feedback=obs)
    evidence = p._fore(z, False)
    z["robust_targets"][2:,26:38] = evidence[:, -12:]
    z[p.TRACE["fore"]] = evidence
    return z


@pytest.mark.parametrize("edit", ["removed", "wrong", "clock", "target", "feedback", "swapped"])
def test_logged_forward_support_requires_24_ticks_live_sensors_and_delivered_target(edit):
    z = _fore_trace()
    case = dict(deadline_public="habrupt")
    key = p.TRACE["fore"]
    assert p._replay(case, z, None, applied=True).shape == (24,20)
    assert np.any(z[key][:, -12:]) and not np.any(z[key][-1, -12:])
    if edit == "removed":
        z.pop(key)
    if edit == "wrong":
        z[key][0, 4] += .1
    if edit == "clock":
        z[key][2, 0] -= 1
    if edit == "target":
        z["robust_targets"][2,26] += .001
    if edit == "feedback":
        z["robust_feedback"][2,15] += 1.
    if edit == "swapped":
        z[p.TRACE["lateral"]] = z.pop(key)
    with pytest.raises((ValueError, AssertionError)):
        p._replay(case, z, None, applied=True)

