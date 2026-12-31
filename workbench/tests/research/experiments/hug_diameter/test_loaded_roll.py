"""Loaded-wrap diagnostics are isolated from Home and teacher evaluation."""
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments.hug_c.fixture import settings_for_replay
from workbench.research.experiments.hug_diameter import loaded_roll as roll
from workbench.tests.research.support.hug_diameter_archive import d200_replay


def _rows():
    return [dict(goal_command=[0., -np.pi/2, -.14, -.45], object_xyz_m=[.4+i*.07, .16, .55],
                 delta_q_deg=[dq3, dq4], roll_duration_s=duration)
            for i, (dq3, dq4, duration) in enumerate(((0, 0, 2), (-8, -10, 5), (8, -3, 11)))]


def test_loaded_commands_dwell_no_home_and_slew():
    rows = _rows()
    settings = settings_for_replay(42)
    commands = roll.commands(rows, settings)
    assert commands.shape == (2000, 3, 4)
    assert np.all(commands[:, :, 0] == 0)
    assert np.all(commands[:100] == [r['goal_command'] for r in rows])
    assert np.all(commands[:150, :, 1] == -np.pi/2)
    assert np.all(commands[:, 0, 2:] == rows[0]['goal_command'][2:])
    np.testing.assert_allclose(np.rad2deg(commands[149, :, 2:]-commands[0, :, 2:])*5,
                               [[0, 0], [-8, -10], [8, -3]])
    assert np.all(commands[149:, :, 2:] == commands[149, :, 2:])
    for i, row in enumerate(rows):
        arrival = 149+100*row['roll_duration_s']
        assert commands[arrival-1, i, 1] < 0
        assert np.all(commands[arrival:, i, 1] == 0.)
    with pytest.raises(ValueError, match='Invalid loaded roll'):
        roll.commands([dict(rows[0], roll_duration_s=1.)], settings)
    with pytest.raises(ValueError, match='budget'):
        roll.commands(rows*171, settings)


def test_per_lane_reverse_gate_persistent_drift_and_final_20_good_ticks():
    admission = roll.Admission(_rows(), settings_for_replay(42))
    zero = np.zeros(3, dtype=bool)
    state = dict(actual=admission.goals.copy(), touch=np.ones((3, 2)), floor=~zero,
                 object_vel=np.zeros((3, 3)), object_ang=np.zeros((3, 3)),
                 fault=zero, wrong=zero, object_pos=admission.origins.copy(),
                 object_quat=np.tile([1., 0., 0., 0.], (3, 1)))
    for k in range(100):
        state['object_pos'][1, 0] = admission.origins[1, 0]+(.051 if k == 0 else 0)
        state['touch'][2, 1] = k != 80
        admission.update(state)
    assert admission.good.tolist() == [100, 0, 19]
    assert admission.peak[1] == pytest.approx(.051)
    assert admission.violations[1, roll.criteria.REASONS.index('xy_limit')]


def test_terminal_fault_wins_over_hold_and_post_fault_motion_is_ignored():
    rows = _rows()
    admission = roll.Admission(rows, settings_for_replay(42))
    admission.good[:] = [80, 100, 19]
    keys = ('a b joint fault tracking prox dist wrong gap floor roll x held count fraction slip').split()
    tape = {k: np.zeros((2000, 3)) for k in keys}
    tape['a'][:] = tape['b'][:] = -1
    tape['a'][900, 1], tape['b'][900, 1] = 1, 2
    tape['prox'][:] = tape['dist'][:] = 1
    tape['dist'][201, 1] = 0
    tape['x'][:] = admission.origins[:, 0] + .001
    tape['x'][149:, 1] -= .004
    tape['x'][901:, 1] -= .1
    tape['count'][900] = 500
    tape['held'][900] = 1
    summary = roll.summarize(rows, admission, tape, {1: 'object/cylinder', 2: 'plate'})
    assert summary['admitted'] == 2 and summary['retained'] == 1
    assert [r['reason'] for r in rows] == ['retained', 'physical_fault', 'admission_failed']
    assert rows[1]['tick'] == 901 and rows[1]['fault_links'] == ['object/cylinder', 'plate']
    assert rows[1]['first_contact_loss_tick'] == 202
    assert rows[1]['settled_delta_x_mm'] == pytest.approx(1)
    assert rows[1]['peak_retreat_mm'] == pytest.approx(4)
    assert rows[1]['preload_delta_x_mm'] == pytest.approx(-4)


def test_complete_design_uses_only_screened_wraps():
    root = Path(__file__).resolve().parents[4]/'evidence/generated/hug-diameter-20261215/results'
    probe = root/'probe200/probe.json'
    if not probe.exists() or not (root/'tight200/selection.json').exists():
        pytest.skip('D200 development artifacts absent')
    with d200_replay(screen=True):
        study, _, rows, _ = roll.design(root/'tight200', probe)
    assert len(rows) == 480
    assert len({r['case_id'] for r in rows}) == 8
    assert all(r['split'] == 'development' for r in rows)
    assert sum(r['anchor'] for r in rows) == 180
    for point in range(1, 9):
        grid = [(*r['delta_q_deg'], r['roll_duration_s']) for r in rows if r['point'] == point]
        assert tuple(grid) == roll.GRID
    assert np.all(roll.commands(rows, study['settings'])[-500:, :, :2] == 0)
