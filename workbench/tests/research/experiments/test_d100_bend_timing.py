"""Timing-only changes to the final D100 Bend stroke and its inferred write times."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.mobile_manipulation.d100_serial import (
    preload_bend2, retime_closure, timeline,
)


def example():
    bank = SimpleNamespace(scale=np.array([-1000., 100., 100., 100.]),
                           origin=np.zeros(4), base_ticks=np.full(4, 2000.),
                           target_low=np.full(4, -1.), high=np.ones(4), dt=.0025)
    path = np.zeros((2001, 4))
    path[1104:, 1] = -.012
    path[1184:, 3] = -.011
    path[1244:, 2] = .013
    path[1320:, 1] = -.022
    path[1469:, 3] = -.023
    # Keep the source sample identifiable even within one encoder tick.
    path[:, 2:] += np.minimum(np.arange(len(path)), 1469)[:, None] * 1e-6
    ticks = np.rint(path * bank.scale + bank.base_ticks).astype(int)
    ticks[:, 3] = 4095 - ticks[:, 3]
    return path, ticks, bank


@pytest.mark.parametrize('bend2_only', [False, True])
def test_compress_only_selected_axes_without_changing_source_or_terminal_pose(bend2_only):
    path, ticks, _ = example()
    before = path.copy(), ticks.copy()
    # 345 original intervals fit exactly into 115 intervals at 3x speed.
    trial = retime_closure(path, ticks, 1239, bend2_only=bend2_only)
    first = 3 if bend2_only else 2
    for new, original, saved in zip(trial, (path, ticks), before):
        np.testing.assert_array_equal(original, saved)
        np.testing.assert_array_equal(new[:, :first], original[:, :first])
        np.testing.assert_array_equal(new[:1125], original[:1125])
        np.testing.assert_array_equal(new[1124:1240, first:], original[1124:1470:3, first:])
        assert np.all(new[1239:, first:] == original[-1, first:])
        np.testing.assert_array_equal(new[1469:], original[1469:])


def test_reject_out_of_stroke_endpoints_moving_tail_and_skipped_goals():
    path, ticks, _ = example()
    for end in (1124, 1469):
        with pytest.raises(ValueError, match='strictly inside'):
            retime_closure(path, ticks, end)
    path[-1, 2] += .001
    with pytest.raises(ValueError, match='fixed final'):
        retime_closure(path, ticks, 1239)
    path[-1] = path[-2]
    # A one-sample pulse between retained indices must never disappear silently.
    path[1125, 3] -= .01
    ticks[1125, 3] += 1
    with pytest.raises(ValueError, match='skipped'):
        retime_closure(path, ticks, 1239)


def test_bias_adds_only_bend2_with_native_direction_and_no_final_offset():
    path, ticks, bank = example()
    original = path.copy(), ticks.copy()
    q, raw = preload_bend2(path, ticks, bank, 40)
    for after, before in zip((q, raw), original):
        np.testing.assert_array_equal(after[:, :3], before[:, :3])
        np.testing.assert_array_equal(after[:1125], before[:1125])
        np.testing.assert_array_equal(after[1460:], before[1460:])
    np.testing.assert_array_equal(path, original[0])
    np.testing.assert_array_equal(ticks, original[1])
    delta = raw[:, 3] - ticks[:, 3]
    np.testing.assert_array_equal(delta[[1124, 1158, 1192, 1392, 1426, 1460]], [0, 20, 40, 40, 20, 0])
    assert np.all((delta >= 0) & (delta <= 40))
    np.testing.assert_allclose(q[1192:1393, 3], path[1192:1393, 3] - 40/bank.scale[3])
    with pytest.raises(ValueError, match='travel'):
        preload_bend2(path, ticks, bank, 101)
    with pytest.raises(ValueError, match='positive'):
        preload_bend2(path, ticks, bank, -1)


def test_bias_trial_rejoins_the_original_measured_clock(tmp_path):
    path, ticks, bank = example()
    capture(tmp_path, path, ticks)
    original, requested, _ = timeline(tmp_path, path, bank)
    trial, adjusted, info = timeline(tmp_path, path, bank, bend2_bias=40)
    assert info['bend2_only'] and info['bend2_bias'] == 40
    np.testing.assert_array_equal(trial[:, :3], original[:, :3])
    np.testing.assert_array_equal(trial[5880:], original[5880:])
    np.testing.assert_array_equal(adjusted[5880:], requested[5880:])
    assert np.max(original[:, 3]-trial[:, 3]) == pytest.approx(.4)


def capture(folder, path, ticks):
    ops = [dict(op='chunk', id='test', offset=i, count=len(path), period_us=10000,
                points=path[i:i+128].tolist()) for i in range(0, len(path), 128)]
    ops.append(dict(op='start', id='test'))
    pilot = [[str(i), 3000+i, 3000+i+.01, op] for i, op in enumerate(ops)]
    received = [[str(i), 83.99+i, 84.+i, op, True, 0] for i, op in enumerate(ops)]
    assert received[-1][2] == 100.
    writes = [(1104, 11.041), (1184, 11.847), (1244, 12.447), (1320, 13.201), (1469, 14.694)]
    robot = dict(received=received, goals=[[100.+t, ticks[i].tolist()] for i, t in writes],
                 goal_profiles=[[[10, 0]]*4]*len(writes), progress=[
                     [99.98, dict(id='test', state='ready', received=2001, consumed=0)],
                     [120.1, dict(id='test', state='completed', received=2001, consumed=2001)]])
    np.save(folder/'expected.npy', ticks)
    (folder/'pilot.json').write_text(json.dumps(pilot))
    (folder/'robot.json').write_text(json.dumps(robot))
    (folder/'acks.json').write_text('{}')


@pytest.mark.parametrize('bend2_only', [False, True])
def test_trial_latches_new_interpolated_writes_and_preserves_surviving_clock(tmp_path, bend2_only):
    path, ticks, bank = example()
    capture(tmp_path, path, ticks)
    sent, requested, info = timeline(tmp_path, path, bank, bend_end=1239, bend2_only=bend2_only)
    # Samples 1144, 1164 and 1239 interpolate to 11.444, 11.6455 and 12.397 s.
    # Bend2 alone retains the observed Bend1 write at sample 1244 (12.447 s).
    writes = ([1104, 1144, 1239, 1244, 1320] if bend2_only else [1104, 1144, 1164, 1239, 1320])
    edges = ([4417, 4578, 4959, 4979, 5281] if bend2_only else [4417, 4578, 4659, 4959, 5281])
    assert info['estimated_writes'] == (2 if bend2_only else 3)
    assert info['updates'] == 5 and info['last_packet_s'] == pytest.approx(13.201)
    np.testing.assert_array_equal(np.flatnonzero(np.diff(sent, axis=0).any(axis=1))+1, edges)
    q, raw = retime_closure(path, ticks, 1239, bend2_only=bend2_only)
    np.testing.assert_array_equal(requested[edges], q[writes])
    raw[:, 3] = 4095 - raw[:, 3]
    np.testing.assert_array_equal(sent[edges], (raw[writes]-bank.base_ticks)/bank.scale)
    nominal, _, control = timeline(tmp_path, path, bank, nominal=True, bend_end=1239,
                                   bend2_only=bend2_only)
    assert control['estimated_writes'] == 0
    np.testing.assert_array_equal(nominal[np.array(writes)*4], sent[edges])
