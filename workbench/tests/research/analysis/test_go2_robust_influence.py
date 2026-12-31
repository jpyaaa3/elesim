import numpy as np
import pytest
from workbench.research.analysis.go2_robust_influence import sensitivity


def test_refit_excludes_the_whole_pair():
    x=np.array([[1.],[2.]])
    full,loo,held=sensitivity(x,np.array([1.,-1.]),x)
    np.testing.assert_allclose(full,[-1/5.5,-2/5.5])
    np.testing.assert_allclose(loo,[[-2/4.5,1/1.5],[-4/4.5,2/1.5]])
    np.testing.assert_allclose(held,[-2/4.5,2/1.5])
    with pytest.raises(ValueError):
        sensitivity(x[:0],np.empty(0),x)
