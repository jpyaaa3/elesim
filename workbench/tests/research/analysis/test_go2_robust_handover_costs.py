import numpy as np
import pytest

from workbench.research.analysis.go2_robust_handover_costs import split, summarize


def test_only_sequential_host_spans_are_charged():
    clocks = dict(command=.2, controller=7., solver=2., contacts=.3, physics=4.)
    nested = dict(read_walk_snapshot=.6, take_running_gait=.4, _sample=1.5,
                  _torques=3.5, payload=.3, pending_host=1., dispatch=1.8, receive=.2)
    data = dict(t={k:np.array([v]) for k,v in clocks.items()},
                handover_fields=list(nested), handover_ms=np.array([list(nested.values())]))
    parts = split(data)
    cost = summarize(parts, np.array([11.3]))
    assert cost['over10'] == 1
    assert cost['mean_parts_ms']['other_controller'] == pytest.approx(.8)
    assert cost['mean_parts_ms']['torque_other'] == pytest.approx(1.5)
    assert 'pending_host' not in parts
    with pytest.raises(AssertionError):
        summarize(parts, np.array([11.2]))


@pytest.mark.parametrize('invalid', [-.1, np.nan, np.inf])
def test_bad_clock_rejected(invalid):
    with pytest.raises(ValueError, match='nested clocks'):
        summarize({'residual':np.array([invalid])}, np.array([invalid]))
