"""Verify the post-fall registration and preservation rules."""
from copy import deepcopy
import pytest

from workbench.research.experiments.go2_receive_trials import eligible, receive


def test_receive_only_changes_the_landing_variant():
    c = dict(condition='C', name='D2', key='WAE', path='D2', group='V', finish=True,
             cmd=[.4, .17, -.43], event_stop=dict(mode='transfer', power=4.5))
    original = deepcopy(c)
    current = receive(c)
    assert c == original
    assert current['name'] == 'C-receive'
    assert current['event_stop'].pop('three_axis') == 'receive'
    current['name'] = c['name']
    assert current == c
    with pytest.raises(ValueError):
        receive(dict(c, switch=[]))


def test_do_not_compensate_a_lost_success_with_a_new_one():
    rows = [dict(condition=i, gained=i>=12, lost=False, verified=True, safe=True)
            for i in range(16)]
    assert eligible(rows)
    with pytest.raises(ValueError):
        eligible(rows[1:]+rows[1:2])
    for attr in ('safe', 'verified', 'lost'):
        assert not eligible([dict(rows[0], **{attr:attr=='lost'}), *rows[1:]])
    assert not eligible([dict(r, gained=False) for r in rows])
