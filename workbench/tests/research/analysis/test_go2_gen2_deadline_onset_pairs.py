"""Independent clock, area, torque and unchanged-prefix checks for public 1227."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_onset_pairs
    return go2_gen2_deadline_onset_pairs


def recorded(release=6, bearing=True, yaw=-.8):
    from workbench.research.support.go2_gen2_deadline_onset import Onset
    n = 40
    a = {key:np.zeros((n,width)) for key,width in dict(
        robust_feedback=52, robust_targets=50, robust_policy_raw=12, write=19, trace=39,
        arm_measured=12, arm_target=4, rl_sensors=26, gen2_dispatch=6).items()}
    a.update(rows=np.zeros((n+1,59)), rl_index=np.zeros((n//2,7)), rl_options=np.zeros((1,37)),
             domain_contacts=np.empty((0,3)), domain_force=np.empty((0,4)),
             pos=np.zeros((n//4,46,3)), quat=np.zeros((n//4,46,4)),
             robust_phase=np.array(["walk"]*release+["decel"]*(n-release)))
    a["rows"][:,0] = np.arange(n+1)
    a["robust_targets"][:,0] = np.arange(n)
    a["write"][:,0] = 1.
    last = np.array([.8,0.,yaw])
    a["robust_feedback"][:release,:3] = last
    loads = np.array([120.,0.,0.,75. if bearing else 7.])
    a["robust_feedback"][:,12:16] = loads
    sample = SimpleNamespace(loads=loads[None,:])
    onset = Onset()
    drop = 10-release

    def factor(age):
        return 1. if age < drop else .68*max(0.,(24-age)/(24-drop))**4

    brake = SimpleNamespace(ramp_factor=factor)
    for k in range(n):
        age = max(-1, k-release)
        nominal = last*factor(age)
        a["trace"][k,:3] = nominal
        a["gen2_dispatch"][k] = [k,age,int(not k%2),*nominal]
        onset.apply(k,age,not k%2,brake,sample,last,nominal)
    b = deepcopy(a)
    log = b["cts_load_ramp"] = np.asarray(onset.rows)
    b["trace"][:,:3] = log[:,7:10]
    b["gen2_dispatch"][:,3:6] = log[:,7:10]
    # A deterministic single-joint command lets motor reconstruction be
    # checked independently of the worker and its dispatch log.
    delta = log[:,7]-log[:,4]
    b["robust_targets"][:,26] = b["robust_targets"][:,38] = delta
    b["trace"][:,3] = b["trace"][:,15] = b["write"][:,7] = 20.*delta
    row = dict(tracking=dict(pauses=[]),stop=dict(release=release,functional=dict(ok=False)))
    case = dict(split="screen",scene=5,n=release)
    return a,b,case,("onset-flat",set(range(16))),row,deepcopy(row)


@pytest.mark.parametrize("release,yaw",[(6,-.8),(7,.8),(8,.8)])
def test_both_clocks_use_actual_dispatch_and_stop_boundaries(audit,release,yaw):
    data = audit.traces(*recorded(release,yaw=yaw))
    stop, = data["stops"]
    assert stop["trigger"] == data["writer"]["trigger"] == data["writer"]["first"] == 10
    for key,step in (("command",2),("command100",1)):
        c = stop[key]
        assert c["ticks"] == list(range(release+release%step,release+24,step))
        assert c["complete"] and c["previous_tick"] == c["ticks"][0]-step
        np.testing.assert_allclose(c["sum_change"],0.,atol=1.e-8)
        assert c["max_drop"][1][0] < c["max_drop"][0][0]


def test_no_support_stays_identical_including_last_state(audit):
    args = recorded(bearing=False)
    result = audit.traces(*args)
    assert result["writer"]["first"] is None and result["stops"][0]["trigger"] is None
    args[1]["rows"][-1,3] = .2
    with pytest.raises(ValueError,match="different physics"):
        audit.traces(*args)


@pytest.mark.parametrize("key,k",[("arm_target",10),("robust_feedback",10),("rows",10),
                                  ("robust_policy_raw",9),("rl_sensors",10),("trace",9)])
def test_reject_altered_inputs_before_intervention(audit,key,k):
    args = recorded()
    args[0][key][k,0] += .01
    with pytest.raises((AssertionError,ValueError)):
        audit.traces(*args)


def test_duplicate_writer_change_still_fails_torque_replay(audit):
    args = recorded()
    for key,col in (("trace",15),("write",7)):
        args[1][key][19,col] += .001
    with pytest.raises(AssertionError):
        audit.traces(*args)


@pytest.mark.parametrize("edit",["late","terminal","reverse","odd_area","cts_area","peak","yaw"])
def test_shape_invariants_independent_of_worker(audit,edit):
    log = recorded()[1]["cts_load_ramp"]
    if edit == "late":
        log[8,4:7] *= .95
    elif edit == "terminal":
        log[30,7] = .01
    elif edit == "reverse":
        log[13,7:10] *= -1.
    elif edit in ("odd_area","cts_area"):
        log[11,7:10] += log[6,4:7]*.001
        if edit=="cts_area":
            log[12,7:10] -= log[6,4:7]*.001
    elif edit == "peak":
        # Keep the two sums unchanged but increase the first 100 Hz drop
        # *after* the initial CTS decrease.
        log[10:30,7:10] = log[10:30,4:7]
        log[10,7:10] += .29*log[6,4:7]
        log[12:30:2,7:10] *= 1.-.29*log[6,4]/log[12:30:2,4].sum()
    elif edit == "yaw":
        log[18,9] *= .99
    with pytest.raises(ValueError):
        audit.check_onset(log,6,10,audit.commands(log,6,10),audit.commands100(log,6,10))


@pytest.mark.parametrize("suffix", ["10","12","20","22","../11"])
def test_only_registered_suffixes(audit,tmp_path,suffix):
    with pytest.raises(ValueError,match="registered"):
        audit.review(tmp_path,suffix,"0"*64)
