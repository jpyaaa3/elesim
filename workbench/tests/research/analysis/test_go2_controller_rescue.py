"""Offline evidence for matched controllers, interrupted receipts and Stand."""
import numpy as np
import pytest

from workbench.research.analysis import go2_controller_rescue as rescue


def test_receive_count_is_not_an_accepted_solution():
    w, src = np.zeros((4,19)), np.zeros((4,7), int)
    w[:, [3,5,6]] = np.array([0,1,1,2])[:,None]
    src[:, 3] = [-1,1,1,1]
    src[:, 4] = [-1,1,1,-1]
    w[[0,3], 1] = 1
    submitted, calls = rescue.ticket_events(w, src)
    np.testing.assert_array_equal(submitted, [False,True,False,True])
    assert calls['submit'] == calls['receive_calls'] == 2
    assert calls['accepted'] == calls['unsuccessful'] == 1
    assert calls['prior_force_ticks'] == calls['max_prior_age'] == 1
    assert not calls['no_ticket_force_ticks']
    w[-1, 6] = 1
    with pytest.raises(ValueError, match='schedule'):
        rescue.ticket_events(w, src)


def test_common_duration_excludes_aborts_and_truncation():
    ordinary = dict(ticks=570, expected=570, fault='')
    assert rescue.matched([ordinary]*3)
    assert not rescue.matched([ordinary, dict(ordinary, ticks=490)])
    assert not rescue.matched([ordinary, dict(ordinary, fault='body_envelope')])


def test_host_time_is_nested_and_contact_belongs_to_its_owner():
    z = dict(ms=np.array([[2., 5., 19., .4, .5]]), elapsed_ms=np.array([7.2]),
             timing=np.array([[0., 1., 2., 5.]]))
    assert rescue.components(z, dict(path='A'))['native'][0] == pytest.approx(5.4)
    z['timing'][0,:2] = [1., 0.]
    assert rescue.components(z, dict(path='D2'))['native'][0] == pytest.approx(7.7)
    z['timing'][0, 2] = 5.
    with pytest.raises(ValueError, match='nested'):
        rescue.components(z, dict(path='D2'))


def test_overrun_lengths_do_not_join_trials_or_disjoint_submit_ticks():
    traces = [rescue.Trace(
        dict(path='A', name='trial'+str(i), n=3), np.repeat('walk', 3),
        dict(native=np.array([11.,10.,12.]), solver_host=np.ones(3)),
        np.array([True,False,True])) for i in range(2)]
    out = list(rescue.summarize(traces, 'check'))
    for key in ('all','submit_receive'):
        item = next(d for d in out if d['metric']=='native' and d['window']==key)
        assert item['longest_over10'] == 1
        assert item['over10'] == 4
        assert item['tick'] == 2


def test_stand_components_preserve_physical_test_even_if_stage_is_stand():
    rows = np.zeros((4,59))
    rows[:,10:14] = 6
    rows[1,20] = np.deg2rad(4.)
    rows[2,44] = .011
    rows[3,10] = 5.
    rows[0,9] = 1
    ref = dict(body=np.zeros(3), feet=np.zeros((4,3)), joints=np.zeros(12), rpy=np.zeros(3))
    out = rescue.stand_components(rows, ref)
    assert out['joint_bad_ticks'] == out['foot_bad_ticks'] == out['load_bad_ticks'] == 1
    assert out['foot_peak_mm'] == pytest.approx(11.)
    rows[:,9] = 1
    with pytest.raises(ValueError, match='physical gate'):
        rescue.stand_components(rows, ref)
