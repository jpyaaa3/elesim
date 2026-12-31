"""Distinguish first Stand, lost Stand, and full terminal Home duration."""

import numpy as np
import pytest

from workbench.research.analysis.go2_longitudinal_error import inspected


@pytest.mark.parametrize('onset,off,first,stable,length', [
    (130, None, 130, 130, 91),
    (98, 101, 98, 102, 119),
    (121, None, 121, 121, 100),
    (None, None, None, None, 0),
])
def test_absolute_release_tick_is_excluded(onset, off, first, stable, length):
    release = 364
    r = np.zeros((release+221, 59))
    r[:release+1, 9] = 1.
    if onset is not None:
        r[release+onset:, 9] = 1.
    if off is not None:
        r[release+off, 9] = 0.
    assert inspected(r, release) == dict(first=first, lost=off, stable_from=stable, final_hold=length)
