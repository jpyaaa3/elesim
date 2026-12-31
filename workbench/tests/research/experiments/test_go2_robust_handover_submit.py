"""CPU-only feedback lifecycle and observer evidence."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_robust_handover_submit import FIELDS, observe
from workbench.research.analysis.go2_robust_handover_submit import split


def test_only_measured_return_is_timed_and_copy_is_lazy():
    tick = [7]
    stage = SimpleNamespace(tick=lambda: tick[0], active=lambda k: k == 8)
    events, rows = [], []
    value = np.arange(13, dtype=np.float32)

    class Result:
        def copy_to_host_async(self):
            events.append('copy')

        def block_until_ready(self):
            raise AssertionError('observer must not synchronize')

        def __array__(self, dtype=None, copy=None):
            events.append('read')
            return value

    raw = Result()
    run = observe(stage, rows)(lambda x, y: (x, y, raw))
    assert run(1, 2)[2] is raw and not rows
    tick[0] = 8
    solution, key, result = run(value, raw)
    assert solution is value and key is raw and not events
    assert result.block_until_ready == raw.block_until_ready
    result.copy_to_host_async()
    assert events == ['copy']
    np.testing.assert_array_equal(np.asarray(result), value)
    assert events == ['copy', 'read']
    assert len(rows[0]) == len(FIELDS) and rows[0][0] == 8
    with pytest.raises(RuntimeError):
        result.copy_to_host_async()
    with pytest.raises(RuntimeError):
        run(1, 2)


def test_reject_cross_tick_read():
    tick = [3]
    stage = SimpleNamespace(active=lambda _: True, tick=lambda: tick[0])
    raw = SimpleNamespace(copy_to_host_async=lambda: None)
    result = observe(stage, [])(lambda: (1, 2, raw))()[2]
    result.copy_to_host_async()
    tick[0] = 4
    with pytest.raises(RuntimeError):
        np.asarray(result)


def test_check_timer_nesting():
    a = dict(submit_fields=FIELDS, submit_trace=np.array([[1, .81, .1, .22], [2, .8, .2, .22]]),
             overlay_fields=['optimizer', 'solver_impl', 'dispatch_work', 'receipt', 'host_overlap'],
             overlay_ms=np.tile([.8, 1.2, 1.6, .3, 0.], (3,1)), handover_received=[1,2],
             control=[0,8,9], tick=[0,13,14], t={'physics':[0,5,5]})
    result = split(a)
    assert result[0]['implementation_other_ms'] == pytest.approx(.29)
    for i, value in enumerate((2., .79, 1.3, .31)):
        invalid = a['submit_trace'].copy()
        invalid[0, i] = value
        with pytest.raises((AssertionError, ValueError)):
            split(dict(a, submit_trace=invalid))
