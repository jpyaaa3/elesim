"""Verify the archived and current signed-brake diagnostic calculations."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_robust_straight as prior
from workbench.research.analysis import go2_robust_straight_probes as probes


@pytest.mark.parametrize('prefix,fields', [('r_touch_',probes.AXIS_FIELDS),
                                           ('r_pred_',probes.PREDICTIVE_FIELDS)])
def test_touchdown_uses_named_applied_column(prefix, fields):
    rows = np.zeros((221,59))
    rows[:,10:14] = 10.
    info = dict(rows=rows, r_heading=0.)
    c = dict(name='test', n=0)
    if prefix == 'r_pred_':
        c['r_robust_predictive'] = 0.
    block = np.zeros((220,len(fields),12))
    block[:,0] = 1.
    block[7:10,fields.index('applied_rad'),5] = .005
    info[prefix+'axis'] = block
    info[prefix+'channels'] = np.array(fields)
    ref = dict(feet=np.zeros((4,3)))
    changes = list(probes.contacts(info,info,c,ref))
    assert [r['active_ticks'] for r in changes] == [0,3,0,0]
    assert changes[1]['first_action'] == 7
    info[prefix+'channels'] = info[prefix+'channels'][::-1]
    with pytest.raises(AssertionError):
        list(probes.contacts(info,info,c,ref))


def test_abort_keeps_first_physical_breach_without_inventing_stand(tmp_path,monkeypatch):
    from workbench.research.analysis import go2_repair_home
    f = tmp_path/'record.npz'
    info = dict(completed=False, primary_pass=False, first_breach_tick=21, first_breach='slip')
    monkeypatch.setattr(go2_repair_home,'inspect',lambda _:info)
    np.savez(f, rows=np.zeros((42,59)), fault='lost_support')
    assert probes.home_score(f,{'key':'S'},10) == (info,[(21,'slip'),(41,'lost_support')])
    np.savez(f, rows=np.zeros((42,59)), fault='')
    with pytest.raises(ValueError,match='incomplete directional'):
        probes.home_score(f,{'key':'S'},10)


def test_slip_counts_contiguous_contact_from_release_only():
    feet = np.zeros((6, 4, 3))
    feet[:, 1, 0] = [10., 10.009, 10.0101, 10.1, 10.2, 10.203]
    feet[:, 0, 2] = np.arange(6)
    loads = np.full((6, 4), 10.)
    loads[3, 1] = 1.
    slip = prior.contact_travel(loads, feet)
    np.testing.assert_allclose(slip[:, 1], [0., 9., 10.1, 0., 0., 3.])
    assert not slip[:, 0].any()
    assert prior.first((slip > 10.).any(1)) == 2


def test_reference_spacing_excludes_selected_row_and_validates_archive():
    bank = np.zeros((3, 24))
    bank[:, 13] = [0., .16, .08]
    obs = np.zeros(24)
    obs[13] = .10
    result = prior.compare_signature(bank, obs, np.array([.1, .06, .02]))
    assert result['selected'] == 2
    assert result['reference_spacing'] == pytest.approx(.08)
    assert result['dq_max_rad_s'] == pytest.approx(.25)
    with pytest.raises(AssertionError):
        prior.compare_signature(bank, obs, np.zeros(3))


def test_error_includes_new_velocity_target_and_changed_travel():
    d = prior.distance_change(.8, .35, .82, .345)
    assert d['target_change_mm'] == pytest.approx(9.6)
    assert d['travel_change_mm'] == pytest.approx(-5.)
    assert d['error_change_mm'] == pytest.approx(-14.6)
    assert d['error_mm'] == pytest.approx(-48.6)


def test_footprint_bound_contains_valid_extreme_attitudes_and_contact_centers():
    vertices = np.array([[.19,.19,-.28],[.19,-.19,-.28],[-.27,.18,-.28],[-.27,-.18,-.28]])
    ref = dict(feet=vertices, rpy=np.array([0.,.006,0.]))
    rng = np.random.default_rng(25)
    for _ in range(60):
        heading = rng.uniform(-np.pi,np.pi)
        angles = [*ref['rpy'][:2],heading] + np.deg2rad([1.,1.,.5])*rng.choice([-1,1],3)
        rotation = Rotation.from_euler('xyz', angles).as_matrix()
        unit = lambda a: np.column_stack((np.cos(a),np.sin(a)))
        xy = vertices[:,:2]+.01*unit(rng.uniform(-np.pi,np.pi,4))
        height = -.28+.005*rng.choice([-1,1],4)
        local_z = (height-xy@rotation[2,:2])/rotation[2,2]
        world = np.column_stack((xy,local_z))@rotation.T
        anchors = world[:,:2]+.01*unit(rng.uniform(-np.pi,np.pi,4))+[7.,-2.]
        assert min(prior.pair_clearance(anchors,heading,ref).values()) >= 0.
    shifted = vertices[:,:2].copy()
    shifted[3,0] -= .09
    assert prior.pair_clearance(shifted,0.,ref)['FL_RR'] < -39.


def test_motor_checks_applied_output_not_nominal_before_pd():
    rows = np.zeros((5, 59))
    rows[:, 10:14] = [60., 5., 0., 60.]
    rows[:, 14:17] = [.8, .04, .1]
    rows[:, 20:32] = [0.] * 4 + [.9] * 4 + [-1.8] * 4
    rows[:, 44:56] = [.2, .12, 0., .2, -.12, 0., -.2, .12, 0., -.2, -.12, 0.]
    write = np.zeros((4, 19))
    write[:, 0] = 1
    write[2:, 1] = 1
    ref = dict(kp=np.full(12, 90.), kd=np.full(12, 6.))
    bounds = np.array([[-3.] * 12, [3.] * 12])
    gait = SimpleNamespace(ref=ref, policy=SimpleNamespace(kp=50., kd=np.sqrt(.625), bounds=bounds))
    probe = probes.BrakeFeedback(1, 0., probes.state(rows[0]))
    for i, w in enumerate(write):
        q = rows[i, 20:32][probes.LEG]
        w[7:] = probe.command(i, probes.state(rows[i]), gait, q if w[1] else q*0., bool(w[1]))
    z = dict(rows=rows, write=write, r_heading=0., r_owned=np.zeros(4),
             source=np.full((4, 7), 3), **probe.export())
    c = dict(n=0, key='S', name='probe', r_robust_straight=1)
    info, axes = probes.motor(z, c, ref, bounds)
    assert info['active_ticks'] == 4
    assert len(axes) == 12
    write[2, 7] += 1.e-4
    with pytest.raises(AssertionError):
        probes.motor(z, c, ref, bounds)


def test_zero_arm_rejects_unrelated_physical_difference():
    z = dict(rows=np.zeros((5, 59)), write=np.zeros((4, 19)), r_target=np.zeros((4, 12)))
    for key in ('stand', 'mu', 'arm0', 'r_heading', 'r_base_table', 'r_ref_body', 'r_ref_rpy',
                'r_ref_joints', 'r_ref_feet', 'r_owned', 'r_knee', 'r_distances', 'fault'):
        z[key] = np.zeros(4)
    a = {k: v.copy() for k, v in z.items()}
    assert probes.check_pair(z, a, 2, 0)['first_write'] is None
    a['rows'][3, 10] = 2.
    with pytest.raises(AssertionError):
        probes.check_pair(z, a, 2, 0)
    a['write'][2, 10] = .01
    assert probes.check_pair(z, a, 2, 1)['first_changed_state'] == 1
    a['write'][2, 10] = 0.
    with pytest.raises(ValueError, match='physical effect'):
        probes.check_pair(z, a, 2, 1)


def test_landing_checker_uses_measured_contact_and_native_gain_envelope():
    rows = np.zeros((45,59))
    rows[:,10:14] = 60.
    rows[:,14] = .8
    rows[:,20:32] = [0.]*4 + [.9]*4 + [-1.8]*4
    feet = np.array([[.2,.19,-.28],[.2,-.19,-.28],[-.26,.19,-.28],[-.26,-.19,-.28]])
    rows[:,44:56] = (feet+[0.,0.,.3]).ravel()
    rows[40:43,[10,13]] = 0.
    rows[40:43,[46,55]] += .015
    rows[40:43,[44,53]] += [.426,.348]
    rows[40:,1] = .35
    rows[40:,14] = .08
    write = np.zeros((44,19))
    write[:,:2] = 1.
    ref = dict(feet=feet, rpy=np.zeros(3), kp=np.full(12,90.), kd=np.full(12,6.))
    bounds = np.array([[-3.]*12,[3.]*12])
    gait = SimpleNamespace(ref=ref, policy=SimpleNamespace(bounds=bounds))
    control = probes.Landing(1, 0., probes.state(rows[0]), ref)
    for t in range(len(write)):
        original = rows[t,20:32][probes.LEG]
        write[t,7:] = control.command(t, probes.state(rows[t]), gait, original, True)
    c = dict(n=0, key='W', name='landing', r_robust_landing=1)
    data = dict(rows=rows, write=write, source=np.full((44,7),3), r_heading=0.,
                r_owned=np.zeros(44), **control.export())
    report, axes = probes.landing_motor(data, c, ref, bounds)
    assert 0 < report['active_ticks'] <= 3
    assert len(axes) == 12
    assert report['max_slew_rad'] < .01
    data['r_touch_leg'][42,0,0] = 0.
    with pytest.raises(AssertionError):
        probes.landing_motor(data, c, ref, bounds)


def test_issued_tangent_is_joined_to_next_contact_solve():
    rows = np.zeros((7,59))
    rows[:,10:14] = np.arange(7)[:,None]+50.
    rows[:,20:32] = [0.]*4+[.8]*4+[-1.8]*4
    rows[2:,44] += .008
    write = np.zeros((6,19))
    write[:,0] = 1.
    native = np.array([0., -5., -2.] * 4)
    ref = dict(kp=np.full(12,90.),kd=np.full(12,6.))
    bounds = np.array([[-3.]*12,[3.]*12])
    gait = SimpleNamespace(ref=ref,policy=SimpleNamespace(kp=50.,kd=np.sqrt(.625),bounds=bounds))
    actor = probes.Tangent(1,probes.state(rows[0]))
    for t in range(6):
        write[t,7:] = actor.command(t,probes.state(rows[t]),gait,native,False)
    contacts = np.ones((6,4,7))
    contacts[:,:,6] = rows[1:,10:14]
    c = dict(n=0,key='S',name='applied',r_robust_tangent=1)
    z = dict(rows=rows, write=write, r_tan_contact=contacts, source=np.full((6,7),3),
             r_owned=np.zeros(6), **actor.export())
    summary, _ = probes.tangent_motor(z,c,ref,bounds)
    assert not summary['max_contact_error_N']
    result = list(probes.contact_response(z,c))
    assert len(result)==24
    assert result[8]['measured_z_N'] == rows[3,10]
    assert result[8]['measured_tick']==result[8]['t']+1
    contacts[:,:,6] = rows[:-1,10:14]
    with pytest.raises(AssertionError):
        probes.tangent_motor(z,c,ref,bounds)
    contacts[:] = 0.
    with pytest.raises(AssertionError):
        probes.tangent_motor(z,c,ref,bounds)
    diagnostic, _ = probes.tangent_motor(z,c,ref,bounds,incomplete_diagnostic=True)
    assert not diagnostic['contact_vector_valid']


def test_matrix_trace_does_not_accept_missing_raw_contact_even_in_diagnostic_mode():
    rows = np.zeros((7,59))
    rows[:,10:14] = np.arange(7)[:,None]+40.
    rows[:,20:32] = [0.]*4+[.8]*4+[-1.8]*4
    rows[:,14] = -.76
    rows[:,3] = .3
    rows[:,16] = .17
    feet = np.array([[.2,.19,-.28],[.2,-.19,-.28],[-.26,.19,-.28],[-.26,-.19,-.28]])
    rows[:,44:56] = (feet+[0.,0.,.3]).ravel()
    write = np.zeros((6,19))
    write[:,0] = 1.
    ref = dict(body=np.array([0.,0.,.3]),feet=feet,rpy=np.zeros(3),kp=np.full(12,90.),kd=np.full(12,6.))
    bounds = np.array([[-3.]*12,[3.]*12])
    gait = SimpleNamespace(ref=ref,policy=SimpleNamespace(kp=50.,kd=np.sqrt(.625),bounds=bounds))
    actor = probes.Predictive(1,0.,probes.state(rows[0]),ref)
    for t in range(6):
        write[t,7:] = actor.command(t,probes.state(rows[t]),gait,np.zeros(12),False)
    contacts = np.ones((6,4,7))
    contacts[:,:,6] = rows[1:,10:14]
    c = dict(n=0,key='S',name='matrix',r_robust_predictive=1)
    z = dict(rows=rows,write=write,r_pred_contact=contacts,source=np.full((6,7),3),
             r_owned=np.zeros(6),r_heading=0.,**actor.export())
    summary,_ = probes.tangent_motor(z,c,ref,bounds)
    assert summary['contact_vector_valid']
    assert summary['active_ticks']>0
    assert list(probes.contact_response(z,c))[0]['measured_z_N'] == 41.
    contacts[:] = 0.
    with pytest.raises(AssertionError):
        probes.tangent_motor(z,c,ref,bounds,incomplete_diagnostic=True)


def test_preload_residual_sign_requires_exact_headroom_and_zero_effect():
    from workbench.research.experiments.go2_robust_straight_predictive import STEP
    dq = np.zeros((4,12))
    ref = np.zeros((4,11,12))
    ref[:,3] = 2.
    ref[:,4] = 21.5
    ref[:2,6:8,0] = -STEP
    ref[:2,4,0] = 25.5
    alt = ref.copy()
    alt[:2,6:8,0] = np.nextafter(-STEP,0.)
    # Slightly smaller than one step, followed by a request at the
    # rounding boundary. The first path requests zero at release.
    alt[2:,6:8,0] = -np.spacing(STEP)
    alt[2:,4,0] = 25.5
    assert probes.preload_margin_audit(alt,ref,dq,1).sum()==2
    for channel in (4,7,8,9,10):
        changed = alt.copy()
        changed[2,channel,0] += 1.e-8
        with pytest.raises((AssertionError,ValueError)):
            probes.preload_margin_audit(changed,ref,dq,1)
