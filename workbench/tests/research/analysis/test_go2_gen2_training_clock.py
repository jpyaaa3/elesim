import numpy as np
import pytest

from workbench.research.analysis.go2_robust_acceptance_trials import training_stop
from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM


@pytest.mark.parametrize("rules,tail", [(FLAT,220),(FLAT,300),(RANDOM,300)])
def test_exact_clock_and_one_tick_late(rules,tail):
    n = 420
    ready = np.zeros(n+tail+1,dtype=bool)
    first = n+rules.tail-rules.hold+1
    ready[first:] = True
    score,issues = training_stop(rules,ready,n)
    assert not issues and score["final_hold"]==rules.hold
    assert score["guard_ticks"]==tail-rules.tail
    ready[first]=False
    score,issues=training_stop(rules,ready,n)
    assert score["final_hold"]==rules.hold-1
    assert issues==[(first,"home"+str(rules.hold))]


def test_extra_hold_detects_loss_without_shifting_original_deadline():
    ready = np.ones(721,dtype=bool)
    ready[641] = False
    ready[720] = False
    score,issues = training_stop(FLAT,ready,420)
    assert score["final_hold"]==220 and issues==[(641,"extra_hold_loss")]
    _,issues = training_stop(RANDOM,ready,420)
    assert issues[0]==(641,"stand_revoked")
    with pytest.raises(ValueError):
        training_stop(RANDOM,ready[:641],420)


def test_same_end_different_deadlines():
    from workbench.research.analysis.go2_gen2_block import check_clocks
    c = dict(credit_version=2,credit_mode="same_tick",path="D2",split="train",n=420,tail=300,
             stratum="arm",branch="nom226101",parent_source="dr226101",
             gen2_walk_support="gravity", robust=dict(mode="gen2"))
    d = dict(c,dynamic=True,gen2_dynamic_support="carriage",branch="dr226101")
    del d["gen2_walk_support"]
    s = dict(criteria_version=2,profile="flat",scored_tail=220,guard_ticks=80,training_only=True,
             ticks=720,release=420,fault="")
    t = dict(s,profile="random",scored_tail=300,guard_ticks=0,arm_track=True,reached=True)
    check_clocks(c,d,s,t)
    for changed in (dict(scored_tail=220),dict(guard_ticks=80),dict(reached=False),
                    dict(arm_track=False),dict(training_only=False),dict(ticks=640)):
        with pytest.raises(ValueError):
            check_clocks(c,d,s,dict(t,**changed))
