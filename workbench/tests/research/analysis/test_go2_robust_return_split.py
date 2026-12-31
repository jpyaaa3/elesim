import numpy as np
import pytest

from workbench.research.analysis.go2_robust_return_split import split_pair, summary
from workbench.research.experiments.go2_robust_context import FEATURES


def sample(on, values):
    x = np.zeros((1, 7+len(FEATURES)))
    x[0,:3] = 2, 1, int(on)
    x[0,7:12] = 1,1,0,0,1
    return dict(options=x, experiment=[0], reward=np.array(values, float),
                returns=[sum(values[2:])])


def test_split_uses_choice_tick_and_excludes_postrelease_from_walking():
    off = sample(False, [10,20,0,2,4])
    on = sample(True, [10,20,1,3,1])
    p = split_pair(off,on,4)
    assert p == split_pair(on,off,4)
    assert (p["walk"],p["brake"],p["total"]) == (2,-3,-1)
    q = split_pair(off, sample(True,[10,20,1,3,5]),4)
    counts = summary([p,q])
    assert counts["stop_larger"] == counts["sign_flip"] == 1
    assert counts["unique_states"] == counts["conflicting_states"] == 1
    assert counts["unavoidable_sign_errors"] == 1


def test_different_observation_or_return_does_not_pair():
    off = sample(False,[0]*6)
    on = sample(True,[0]*6)
    on["options"][0,13] = 1.
    with pytest.raises(ValueError):
        split_pair(on,off,4)
    on["options"][0,13] = 0.
    on["returns"][0] = 1.
    with pytest.raises(ValueError):
        split_pair(on,off,4)
