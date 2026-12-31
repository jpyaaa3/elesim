import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_span_report as report


def stream(offset):
    n = len(offset)
    y = np.zeros((n,50))
    y[:,14] = y[:,38] = offset
    rows = np.zeros((n+1,59))
    rows[:,0] = np.arange(n+1)
    return dict(rows=rows, write=np.zeros((n,19)), robust_targets=y,
                robust_phase=np.array(["walk"]*n), robust_feedback=np.zeros((n,52)),
                robust_policy_raw=np.zeros((n,12)), rl_sensors=np.zeros((n,26)))


def test_independent_actor_clock():
    assert report.observe(stream([.01,.01,.02,.02]),"parent") == (.02,.01)
    assert report.observe(stream([0.,0.]),"off") == (0.,0.)
    with pytest.raises(ValueError):
        report.observe(stream([.001,.001]),"off")


@pytest.mark.parametrize("bad", [[.0001,0.], [.011,.011], [0.,0.,.03,.03],
                                  np.repeat(np.arange(1,6)*.01,2)])
def test_reject_hidden_tick_or_slew_change(bad):
    with pytest.raises(ValueError,match="50 Hz"):
        report.observe(stream(bad),"parent")
