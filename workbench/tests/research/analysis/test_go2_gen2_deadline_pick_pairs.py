"""Independent controller and writer clocks for the 1232 public comparison."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_pick_pairs
    # The fixture deliberately replaces the worker's replay. A broken log
    # or motor must be detected by the independent checker even if it passes.
    monkeypatch.setitem(sys.modules,"workbench.research.support.go2_gen2_deadline_lateral_pick",
                        SimpleNamespace(verify=Mock()))
    return go2_gen2_deadline_pick_pairs


def example(*, pick=True, first=38):
    n = 116
    a = {key: np.zeros((n,width)) for key,width in dict(
        robust_feedback=52, robust_targets=50, robust_policy_raw=12, write=19, trace=39,
        rl_sensors=26, arm_measured=12, arm_target=4, gen2_dispatch=6, gen2_material=4).items()}
    a.update(rows=np.zeros((n+1,59)), robust_phase=np.full(n,"walk",dtype="U10"),
             rl_index=np.zeros((n//2,7)), rl_options=np.zeros((2,37)),
             domain_contacts=np.empty((0,3)), domain_force=np.empty((0,4)),
             pos=np.zeros((n//4,46,3)), quat=np.zeros((n//4,46,4)),
             held_ticks=np.arange(-10,n+1), held_samples=np.zeros((n+11,12)),
             g2_support=np.zeros((n+11,17)), gen2_reaction=np.zeros((n,4,3)))
    a["rows"][:,0] = np.arange(n+1)
    a["robust_targets"][:,0] = np.arange(n)
    a["write"][:,0] = 1
    a["rl_options"][:,0] = [0,36]
    a["robust_feedback"][:6,:3] = [0.,.35,.8]
    a["robust_feedback"][60:68,:3] = [0.,-.35,.8]
    for r,end in ((6,60),(68,n)):
        a["robust_phase"][r:r+24] = "decel"
        a["robust_phase"][r+24:r+30] = "transfer"
        a["robust_phase"][r+30:end] = "place_RR"
        a["write"][r+24:end,1] = a["robust_targets"][r+24:end,1] = 1
    b = deepcopy(a)
    b["cts_pick_log"] = np.empty((0,9))
    if pick:
        b["cts_pick_log"] = np.array([[36,6,0,3,2,-.01,.03,.04,98.],
                                      [98,68,0,2,1,-.02,.02,-.01,91.]])
        b["robust_phase"][36:60] = "place_RL"
        b["robust_phase"][98:] = "place_FR"
        b["rl_options"][1,1] = 3
        if first is not None:
            b["write"][first,-1] = b["robust_targets"][first,-1] = .002
            b["rows"][first+1,1] = .01
            b["gen2_reaction"][first,0,2] = 10.
    pause = dict(release=6, restart=60, first_fresh_cts=61, ok=True, precision=dict(ok=False))
    row = dict(tracking=dict(pauses=[pause]),stop=dict(
        release=68, complete=True, functional=dict(ok=True), strict=dict(ok=True)))
    case = dict(split="screen",scene=5,n=68)
    return a,b,case,("lateral-pick",set(range(16))),row,deepcopy(row)


@pytest.mark.parametrize("first", [36,38,None])
def test_separate_phase_and_write_clocks_including_both_stops(audit,first):
    args = example(first=first)
    detail = audit.traces(*args)
    sys.modules["workbench.research.support.go2_gen2_deadline_lateral_pick"].verify.assert_called_once_with(
        args[2],args[1],args[3])
    assert detail["writer"]["trigger"] == 36 and detail["writer"]["first"] == first
    assert [p["replacement_leg"] for p in detail["picks"]] == [2,1]
    pause,final = detail["stops"]
    assert pause["trigger"] == 36 and pause["pulse"]["first_fresh_cts"] == 61
    assert pause["pulse"]["restarted"] and not pause["pulse"]["precise_stand"]
    assert final["changed_ticks"] == [98] and final["original"]["restarted"] is None
    assert final["pulse"]["observed_end"] and final["pulse"]["precise_stand"]
    if first:
        assert pause["pulse"]["max_distance_m"] == .01


@pytest.mark.parametrize("key,k", [("robust_feedback",36),("rl_sensors",38),("rows",38),
                                   ("arm_target",38),("gen2_material",38),("gen2_reaction",37),
                                   ("held_samples",48),("g2_support",48),("rl_options",0),
                                   ("rl_index",17),("robust_policy_raw",35)])
def test_input_or_actor_drift_precedes_write(audit,key,k):
    args = example()
    args[1][key][k,1] += .001
    with pytest.raises(ValueError):
        audit.traces(*args)


@pytest.mark.parametrize("column,value", [(0,35),(0,36.2),(1,5),(2,-1),(3,0),(4,3),(5,np.nan)])
def test_independent_rejection_even_with_worker_success(audit,column,value):
    args = example()
    args[1]["cts_pick_log"][0,column] = value
    with pytest.raises(ValueError):
        audit.traces(*args)


def test_earlier_write_or_wrong_position_replay_is_not_a_pick(audit):
    with pytest.raises(ValueError,match="unexplained prefix"):
        audit.traces(*example(first=35))
    args = example()
    args[1]["write"][38,-1] += .001
    with pytest.raises(AssertionError):
        audit.traces(*args)


def test_untouched_pair_has_full_trajectory_identity(audit):
    args = example(pick=False)
    detail = audit.traces(*args)
    assert not detail["picks"] and detail["writer"]["first"] is None
    args[1]["robust_phase"][-1] = "hold"
    with pytest.raises(ValueError):
        audit.traces(*args)


def test_unreached_final_stop_is_not_a_success(audit):
    args = example(pick=False)
    row = args[-1]
    row["stop"]["complete"] = False
    result = audit.window(args[0]["rows"][:65], audit.swing.stop_plan(row)[-1], row)
    assert not result["reached"] and not result["observed_end"]
    assert result["stand"] is result["precise_stand"] is None


def test_real_adapter_accepts_extra_state_after_last_motor_write(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_pick_pairs as verifier
    args = example(pick=False)
    for z in args[:2]:
        walking = z["robust_phase"] == "walk"
        z["trace"][walking,:3] = z["robust_feedback"][walking,:3] = [.8,0.,.8]
    assert verifier.traces(*args)["writer"]["first"] is None
    args[1]["rows"] = args[1]["rows"][:-1]
    with pytest.raises(ValueError):
        verifier.traces(*args)
