"""Motor packet ordering, encoder direction and unchanged tracking limits."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.mobile_manipulation.d100_serial import (
    metrics, recorded_closure, timeline,
)


@pytest.mark.parametrize('prepared', [True, False])
def test_recorded_closure_distinguishes_old_and_corrected_uploads(tmp_path, prepared):
    original = np.zeros((2001, 4))
    corrected = original.copy()
    corrected[1192:1393, 3] -= 40*2*np.pi/(5*4095)

    def classify(q):
        points = q.tolist()
        ops = ([dict(op='chunk', points=points[i:i+128]) for i in range(0, len(q), 128)]
               + [dict(op='start'), dict(op='keepalive')]) if prepared else points
        (tmp_path/'pilot.json').write_text(json.dumps([[str(i), 0., i, op]
                                                      for i, op in enumerate(ops)]))
        return recorded_closure(tmp_path, corrected, original)

    assert classify(original) is False
    assert classify(corrected) is True
    with pytest.raises(ValueError, match='Unknown Robot D100'):
        classify(2*corrected)


def test_irregular_packets_latch_after_arrival_without_merging(tmp_path):
    bank = SimpleNamespace(scale=np.array([-1000., 100., 100., 100.]),
                           origin=np.zeros(4), base_ticks=np.full(4, 2000.),
                           target_low=np.full(4, -1.), high=np.ones(4), dt=.0025)
    path = np.zeros((2001, 4))
    path[1:, 3] = .01
    path[2:, 1] = -.02
    expected = np.rint(path*bank.scale + bank.base_ticks).astype(int)
    expected[:, 3] = 4095 - expected[:, 3]
    np.save(tmp_path/'expected.npy', expected)
    pilot = [[str(i), 100+i/100, i+1, q.tolist(), False] for i, q in enumerate(path)]
    (tmp_path/'pilot.json').write_text(json.dumps(pilot))
    raw = [[100.041, expected[1].tolist()], [100.048, expected[2].tolist()]]
    (tmp_path/'robot.json').write_text(json.dumps(dict(goals=raw)))
    sent, requested, info = timeline(tmp_path, path, bank)
    assert info['updates'] == 2 and 0 <= info['max_latch_delay_ms'] < 2.5
    np.testing.assert_array_equal(sent[[16, 17, 19, 20]], path[[0, 1, 1, 2]])
    np.testing.assert_array_equal(requested[-1], path[-1])
    (tmp_path/'robot.json').write_text(json.dumps(dict(goals=raw[1:])))
    with pytest.raises(AssertionError):
        timeline(tmp_path, path, bank)


def test_tracking_limits_are_inclusive():
    command = np.zeros((2, 4))
    actual = np.array([[.008, .12, .12, .12], [0, -.120001, 0, 0]])
    report = metrics(actual, command, .0025)
    assert report['first_axis'] == 2
    assert report['first_excess_s'] == .0025


def test_preloaded_path_uses_only_robot_clock_and_validated_wire_goals(tmp_path):
    bank = SimpleNamespace(scale=np.array([-1000., 100., 100., 100.]),
                           origin=np.zeros(4), base_ticks=np.full(4, 2000.),
                           target_low=np.full(4, -1.), high=np.ones(4), dt=.0025)
    path = np.zeros((2001, 4))
    path[1:, 3] = .011
    path[3:, 1] = -.022
    path[4:, 1] = -.023  # Different q, same motor ticks, no extra packet.
    expected = np.rint(path*bank.scale + bank.base_ticks).astype(int)
    expected[:, 3] = 4095 - expected[:, 3]
    np.save(tmp_path/'expected.npy', expected)
    ops = [dict(op='chunk', id='test', offset=i, count=2001, period_us=10000,
                points=path[i:i+128].tolist()) for i in range(0, len(path), 128)]
    ops.extend([dict(op='start', id='test', start_q=path[0].tolist()), dict(op='keepalive', id='test')])
    pilot = [[str(i), 3000000+i*.025, 3000000+i*.025+.001, op] for i, op in enumerate(ops)]
    rx = [[str(i), 99.59+i*.025, 99.6+i*.025, op, True, 0] for i, op in enumerate(ops)]
    assert rx[-2][2] == 100.
    robot = dict(received=rx, goals=[[100.013, expected[1].tolist()], [100.037, expected[3].tolist()]],
                 goal_profiles=[[[10, 0]]*4]*2, progress=[
                     [99.98, dict(id='test', state='ready', received=2001, consumed=0)],
                     [120.1, dict(id='test', state='completed', received=2001, consumed=2001)]])
    (tmp_path/'pilot.json').write_text(json.dumps(pilot))
    (tmp_path/'acks.json').write_text(json.dumps({'pause': []}))
    recording = tmp_path/'robot.json'
    recording.write_text(json.dumps(robot))
    sent, requested, info = timeline(tmp_path, path, bank)
    assert info['updates'] == 2 and info['time_origin'] == 'robot_start_applied'
    np.testing.assert_array_equal(requested[[5, 6, 14, 15, -1]], path[[0, 1, 1, 3, 3]])
    np.testing.assert_allclose(sent[15], [0, -.02, 0, .01])
    assert info['max_latch_delay_ms'] == pytest.approx(2.)
    nominal, _, _ = timeline(tmp_path, path, bank, nominal=True)
    np.testing.assert_allclose(nominal[[4, 12]], sent[[6, 15]])
    for bad in [dict(progress=robot['progress'][:1]), dict(goal_profiles=[[[10, 218]]*4]*2),
                dict(goals=robot['goals'][::-1]), dict(received=rx[1:])]:
        recording.write_text(json.dumps({**robot, **bad}))
        with pytest.raises(AssertionError):
            timeline(tmp_path, path, bank)
