import numpy as np
import pytest

from workbench.research.analysis.go2_robust_timing_fit import solve


def test_same_observation_critical_action_overrides_walk():
    for sign in (1,-1):
        x = [[1.],[1.]]
        w = solve(x,[-20.*sign,0.],[[True,True],[sign<0,sign>0]],[0.])
        assert w[0]*sign >= .009999


def test_incompatible_identical_draws_rejected():
    with pytest.raises(ValueError,match='incompatible'):
        solve([[1.],[1.]],[0.,0.],[[True,False],[False,True]],[0.])


def test_no_reliable_pair_retains_parent():
    np.testing.assert_array_equal(solve([[1.]],[500.],[[False,False]],[.3]),[.3])
