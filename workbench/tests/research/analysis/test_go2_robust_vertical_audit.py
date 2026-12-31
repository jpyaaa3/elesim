"""Check measured overlaps independently from the handover command."""
import numpy as np
import pytest

from workbench.research.analysis.go2_robust_vertical import contact_report, inspect_gate, outside_limits
from workbench.tests.research.experiments.test_go2_robust_vertical import rig, step


def observed():
    control, sample = rig()
    rows = np.zeros((36, 59))
    for i, row in enumerate(rows):
        if i >= 22:
            sample['load'][[1, 2]] = [25., 33.]
        if i >= 25:
            sample['load'][[0, 3]] = 0.
        step(control, sample, i)
        row[4:7] = np.rad2deg([0., .02, .1])
        row[10:14] = sample['load']
        row[44:56] = sample['feet'].ravel()
    return rows, control.export(), control.bounds[:, np.arange(12).reshape(3, 4).T.ravel()]


def test_approval_requires_two_consecutive_joint_samples():
    rows, trace, bounds = observed()
    result = inspect_gate(trace, rows, bounds)
    assert result['first_release'] == 43
    actual = contact_report(rows)
    assert actual['measured_overlap'] and actual['actual_first_loss'] == 45
    assert actual['rear_contact_tick'] == 42 and actual['rear_contact_N'] == 33.
    trace['r_vertical_tick'][22, 8] = 1.
    with pytest.raises(AssertionError):
        inspect_gate(trace, rows, bounds)


def test_one_foot_already_departed_even_though_the_controller_waited():
    rows, _, _ = observed()
    rows[20, 10] = 0.
    result = contact_report(rows)
    assert not result['measured_overlap'] and result['actual_first_loss'] == 40
    assert result['simultaneous_tick'] == 43


def test_tampered_world_displacement_rejected():
    rows, trace, bounds = observed()
    trace['r_vertical_axis'][8, 2, 2] += .01
    with pytest.raises(AssertionError):
        inspect_gate(trace, rows, bounds)


def test_zero_reach_requires_exact_retention_despite_pd_roundoff():
    rows, trace, bounds = observed()
    rec = trace['r_vertical_leg'][22]
    axis = trace['r_vertical_axis'][22]
    rec[3, 5] = 0.
    axis[:, 11] = -.69
    axis[0, 3] = np.nextafter(axis[1, 3], np.inf)
    axis[2, 3::4] = axis[1, 3::4]
    result = inspect_gate(trace, rows, bounds)
    assert result['zero_reach_inherited_outside'] == 1
    axis[2, 3] = np.nextafter(axis[1, 3], np.inf)
    with pytest.raises(AssertionError):
        inspect_gate(trace, rows, bounds)


def test_out_of_bounds_written_by_new_command_is_rejected_without_tolerance():
    rows, trace, bounds = observed()
    base = trace['r_vertical_axis'][:, 1]
    base[22, 11] = -.69
    sent = base.copy()
    result = outside_limits(trace, rows, sent, bounds)
    assert result['inherited_outside_axes'] == result['sent_outside_axes'] == 1
    sent[22, 11] = np.nextafter(sent[22, 11], np.inf)
    with pytest.raises(ValueError, match='new out-of-range'):
        outside_limits(trace, rows, sent, bounds)
