"""Both actuator and actor clocks must retain the same committed command sums."""
import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_onset_limit import latest


@pytest.mark.parametrize("hold, power",[(0,1),(3,4),(5,2),(2,3),(8,1)])
def test_prefix_and_both_clocks(hold,power):
    x=np.minimum(1.,(24.-np.arange(25))/(24.-hold))**power
    k,y=latest(x)
    assert k==2*(hold//2+1)
    np.testing.assert_array_equal(x[:k],y[:k])
    assert y[k]>=x[k]-1.e-9
    assert y[-1]==pytest.approx(0.)
    for step in (1,2):
        assert y[::step].sum()==pytest.approx(x[::step].sum())
        assert np.diff(y[::step]).max()<1.e-9
        assert np.diff(y[::step]).min()>=np.diff(x[::step]).min()-1.e-9
    if power==1 and hold%2==0:
        np.testing.assert_allclose(y,x,atol=1.e-8)


def test_first_command_cannot_exceed_remaining_actor_sum():
    x=np.r_[1.,1.,.2,.1,np.zeros(21)]
    k,y=latest(x)
    assert k==2 and y[k]==pytest.approx(.2)


@pytest.mark.parametrize("x",[np.ones(25),np.zeros(23),np.r_[np.ones(24),0.],
                              np.r_[1.,.4,.5,np.zeros(22)],np.r_[1.,np.nan,np.zeros(23)]])
def test_reject_malformed_ramps(x):
    with pytest.raises(ValueError):
        latest(x)
