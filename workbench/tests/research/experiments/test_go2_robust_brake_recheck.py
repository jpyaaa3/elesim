import numpy as np
from workbench.research.experiments.go2_robust_brake_recheck import ContextPolicy,RecheckPolicy


def test_recheck_is_one_shot_and_cannot_clear_walk_or_landing_options(monkeypatch):
    policy=RecheckPolicy.__new__(RecheckPolicy)
    policy.options={2:1,3:2,4:3}
    policy.rechecked=False
    policy.released=31
    monkeypatch.setattr(ContextPolicy,'step',lambda *args: None)
    for tick in range(31,44):
        policy.step(tick,None,np.zeros(3),'decel',None)
        assert 3 in policy.options
    policy.step(44,None,np.zeros(3),'decel',None)
    assert policy.options=={2:1,4:3}
    policy.options[3]=4
    policy.step(46,None,np.zeros(3),'decel',None)
    assert policy.options[3]==4
    policy.step(47,None,np.ones(3),'walk',None)
    assert not policy.rechecked
