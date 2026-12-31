from dataclasses import replace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM, criteria, registered
from workbench.research.analysis.go2_gen2_disturbance import impact, tracking_windows
from workbench.research.analysis.go2_robust_acceptance_trials import movement, stand_window
from workbench.research.analysis.go2_gen2_panels import Measurement


@pytest.mark.parametrize("rules", [FLAT, RANDOM])
def test_confirmation_and_exact_hold(rules):
    mask = [False]*(rules.tail-rules.hold)+[True]*rules.hold
    mask[1] = True
    m, errors = rules.stand(mask, 350)
    assert not errors and m["confirmed_tick"] == rules.tail-rules.hold+5
    assert rules.safe(mask, rules.tilt)
    assert not rules.safe(mask, rules.tilt+.001)
    mask[-rules.hold] = False
    assert not rules.safe(mask, 0)
    mask[0:5] = [True]*5
    assert (356,"stand_revoked") in rules.stand(mask,350)[1]
    with pytest.raises(ValueError):
        rules.stand(mask[:-1])


def test_unchanged_precision_and_registration():
    mask = np.array([True,False]+[True]*218)
    assert stand_window(mask,0)[1] == [(2,"stand_revoked")]
    assert FLAT.safe(mask.tolist(),10)
    assert not RANDOM.safe(mask.tolist(),10)
    assert registered(dict(dynamic=True,tail=220))["tail"] == 300
    assert criteria(dict(switch=[(120,[0,0,0])])) == FLAT
    for case in (dict(suite="R"), dict(pose="capture")):
        with pytest.raises(ValueError):
            criteria(case)


@pytest.mark.parametrize("rules,pct,ok",[(FLAT,90,True),(FLAT,89,False),(RANDOM,85,True),
                                          (RANDOM,115,True),(RANDOM,116,False)])
def test_tracking(rules,pct,ok):
    rows = np.zeros((351,59))
    rows[:,1] = -.008*np.arange(351)*pct/100
    _, events = movement(rows,dict(key="S"),np.arange(351)==0,rules=rules)
    assert (not events) == ok


def test_push_history_and_tracking():
    trace = np.ones((10,4))
    trace[:,0] = np.arange(100,110)
    u = np.ones((350,3))
    p = impact(dict(push=.5),dict(domain_force=trace),350)
    assert tracking_windows([(150,350)],u,p) == [(160,210),(160,350)]
    with pytest.raises(ValueError):
        tracking_windows([(100,150)],u,p)
    with pytest.raises(ValueError):
        impact({},dict(domain_force=trace),350)
    trace[-1,0] += 1
    with pytest.raises(ValueError):
        impact(dict(push=.5),dict(domain_force=trace),350)


def test_stage_one_requires_complete_random_evidence():
    r=Measurement("x","WQ","axis","y",True,True,14.,0,0,(False,)*200+(True,)*100,True,True,"random")
    assert r.safe_motion()
    assert not replace(r,stand=r.stand[-220:]).safe_motion()
    assert not replace(r,profile="flat").safe_motion()


def test_frozen_selection():
    from workbench.research.support.go2_gen2_criteria import frozen_tail
    item = dict(condition=dict(dynamic=True))
    assert frozen_tail({},item)==220
    assert frozen_tail(dict(criteria_version=2),item)==300
    for field in (dict(split="G"),dict(group="R"),dict(condition=dict(pose="capture"))):
        assert frozen_tail(dict(criteria_version=2),dict(item,**field))==220
    with pytest.raises(ValueError):
        frozen_tail(dict(criteria_version=3),item)
