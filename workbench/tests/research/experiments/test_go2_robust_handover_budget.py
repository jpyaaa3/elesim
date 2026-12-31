"""Host clock classification must follow packets, not the nominal 50 Hz cadence."""
import numpy as np
import pytest

from workbench.research.analysis.go2_robust_handover_budget import profile


def example():
    owner = np.array([2, 1, 1, 1, 1, 2, 1])
    solve = np.array([0, 1, 0, 1, 1, 0, 1])
    write, source = np.zeros((7, 6)), np.zeros((7, 7))
    write[:, 5] = source[:, 3] = solve.cumsum()
    source[:, 4] = [-1, 1, 1, 3, 4, -1, 6]
    return dict(k=7, case=dict(n=6), owner=owner, change=np.diff(owner, prepend=2) != 0,
                handover_received=[1], write=write, source=source,
                t=dict(solver=solve*2., physics=np.full(7, 5.)),
                handover_fields=['dispatch', 'receive', 'pending_host', '_torques'],
                handover_ms=np.tile([1.5, .5, .75, 3.], (7, 1)),
                tick=np.array([8., 14., 10., 12., 11., 8., 30.]), control=np.full(7, 9.))


def test_extra_solve_and_tail_boundary():
    row, = profile(example())
    assert row['end'] == 5 and row['residual_without_calls_ms'] == 12.
    assert row['subsequent_solve']['full']['longest_over10'] == 2
    assert row['subsequent_solve']['excess_ms'] == 3.
    assert row['hold']['full']['over10'] == 0


def test_stale_source():
    a = example()
    a['source'][3, 4] = 1
    with pytest.raises(ValueError, match='fresh measured'):
        profile(a)


def test_missing_solve_clock():
    a = example()
    a['t']['solver'][4] = 0
    with pytest.raises(AssertionError):
        profile(a)
