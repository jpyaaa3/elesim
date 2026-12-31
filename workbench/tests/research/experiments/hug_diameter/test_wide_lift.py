"""Loaded-roll command controls, independent of Genesis and replay verdicts."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import geometry, wide_lift as lift
from workbench.tests.research.support.hug_diameter_archive import verify_inputs
from workbench.research.experiments.hug_diameter import wide_lift_acquire as acquire
from workbench.research.experiments.hug_diameter import wide_lift_audit as audit
from workbench.research.experiments.hug_diameter import wide_lift_balance as balance
from workbench.research.experiments.hug_diameter import wide_lift_bearing as bearing
from workbench.research.experiments.hug_diameter import wide_lift_braking as braking
from workbench.research.experiments.hug_diameter import wide_lift_catch as catch
from workbench.research.experiments.hug_diameter import wide_lift_cusp as cusp
from workbench.research.experiments.hug_diameter import wide_lift_deep as deep
from workbench.research.experiments.hug_diameter import wide_lift_deeper as deeper
from workbench.research.experiments.hug_diameter import wide_lift_diagnostics as diagnostics
from workbench.research.experiments.hug_diameter import wide_lift_dip as dip
from workbench.research.experiments.hug_diameter import wide_lift_drain as drain
from workbench.research.experiments.hug_diameter import wide_lift_ease as ease
from workbench.research.experiments.hug_diameter import wide_lift_edge as edge
from workbench.research.experiments.hug_diameter import wide_lift_entry as entry
from workbench.research.experiments.hug_diameter import wide_lift_glide as glide
from workbench.research.experiments.hug_diameter import wide_lift_impact as impact
from workbench.research.experiments.hug_diameter import wide_lift_late as late
from workbench.research.experiments.hug_diameter import wide_lift_lean as lean
from workbench.research.experiments.hug_diameter import wide_lift_lerp as lerp
from workbench.research.experiments.hug_diameter import wide_lift_limits as limits
from workbench.research.experiments.hug_diameter import wide_lift_motion as motion
from workbench.research.experiments.hug_diameter import wide_lift_noslip as noslip
from workbench.research.experiments.hug_diameter import wide_lift_pulse as pulse
from workbench.research.experiments.hug_diameter import wide_lift_reach as reach
from workbench.research.experiments.hug_diameter import wide_lift_roll as roll
from workbench.research.experiments.hug_diameter import wide_lift_seat as seat
from workbench.research.experiments.hug_diameter import wide_lift_slip as slip
from workbench.research.experiments.hug_diameter import wide_lift_spatial as spatial
from workbench.research.experiments.hug_diameter import wide_lift_track as track
from workbench.research.experiments.hug_diameter import wide_lift_transfer as transfer
from workbench.research.experiments.hug_diameter import wide_lift_unload as unload
from workbench.research.experiments.hug_diameter import wide_lift_velocity as velocity
from workbench.research.experiments.hug_diameter import wide_lift_wrap as wrap
from workbench.research.experiments.hug_diameter import wide_transition as transition


OLD = Path(__file__).resolve().parents[4]/'evidence/generated/hug-diameter-20261215'
NEW = OLD.parent/'hug-wide-20261216'


def test_narrow_end_follows_actual_q3_support(monkeypatch):
    def solver(op, d, kernel, step, points):
        assert op == 'fibers' and step == .1
        return [[[-130., -120.]] if -40 <= q <= -30 else [] for q in points]
    monkeypatch.setattr(geometry, '_run', solver)
    base, start, end = lift.postures(250., 'mock')
    assert base == (-40., -130.) and start[0] < end[0] <= -30
    with pytest.raises(ValueError, match='150'):
        lift.postures(251., 'mock')


@pytest.fixture(scope='module')
def d150_kernel(tmp_path_factory):
    if not (OLD/'bank/d150.npz').exists():
        pytest.skip('D150 development bank unavailable')
    verify_inputs('geometry/kernel.js', 'bank/d150.npz')
    previous = (OLD/'geometry/kernel.js').read_text()
    current = geometry.current_kernel(tmp_path_factory.mktemp('d150'))
    assert geometry._ENVELOPE.sub('', previous) == geometry._ENVELOPE.sub('', current)
    old_model, new_model = (json.loads(geometry._ENVELOPE.search(k)[1])['model_sha256']
                            for k in (previous, current))
    if old_model != new_model:
        with pytest.raises(ValueError, match='preparation envelope'):
            geometry.load_kernel(OLD/'geometry/kernel.js')
    else:
        assert geometry.load_kernel(OLD/'geometry/kernel.js') == current
    return current


@pytest.mark.skipif(not shutil.which('node'), reason='Mapper needs Node.js')
def test_full_d150_reference_and_linear_roll_ablations(d150_kernel):
    verify_inputs('extension/extend-175.json', 'extension/extend-175.npz')
    kernel = d150_kernel
    with np.load(OLD/'bank/d150.npz', allow_pickle=False) as data:
        anchors = data['paths']
        meta = json.loads(str(data['meta']))
    np.testing.assert_array_equal(lift.VERTICES, meta['vertices'])
    np.testing.assert_array_equal(lift.EVENTS, meta['events'])
    with np.load(OLD/'extension/extend-175.npz', allow_pickle=False) as data:
        prior = data['commands']
    manifest = json.loads((OLD/'extension/extend-175.json').read_text())
    for row in manifest['rows']:
        if row['method'] != 'd150-q55-p7.5':
            continue
        w = row['weights']
        source = np.tensordot(w, anchors, axes=1)
        c = lift.candidates(175., source, kernel, w, row['q_deg'])
        np.testing.assert_allclose(c['base'], prior[row['lane']], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(c['push'][:, 1:], c['push_slide'][:, 1:])
        np.testing.assert_array_equal(c['push'][:, :2], c['push_early'][:, :2])
        np.testing.assert_array_equal(c['soft'][:, :3], c['firm'][:, :3])
        np.testing.assert_allclose(c['push'][-1], c['open'][-1], rtol=0, atol=1e-14)
        assert c['push_slide'][735, 0] == -.010 and c['push_fast'][930, 1] == 0
        assert len(c) == 8
        for path in c.values():
            assert lift.validate(path) is path
        np.testing.assert_array_equal(source, np.tensordot(w, anchors, axes=1))
    if (NEW/'geometry/lattice-250.json').exists():
        for row in json.loads((NEW/'geometry/lattice-250.json').read_text())['lattice']:
            w = row['weights']
            assert len(lift.candidates(250., np.tensordot(w, anchors, axes=1),
                                       kernel, w, row['q_deg'])) == 8


def test_force_order_and_material_motion_are_invariant_under_a_b_swap():
    # Cylinder moves +1 mm in X over 10 ms, while touching a stationary link.
    poses = np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1))
    cylinder = poses.copy()
    cylinder[1, 0] = .001
    raw = np.array([[0, 1, 47, 4, .001, 0., 0., 0., 0., 1., -2., 0., 5., .0005],
                    [0, 1, 4, 47, .001, 0., 0., 0., 0., -1., 2., 0., -5., .0005]])
    data = audit.forces(raw, 47, {4: 'node1'}, ['node1'], poses[:, None], cylinder)
    np.testing.assert_allclose(data[0], data[1])
    np.testing.assert_allclose(data[0, 8:], [-2., 0., 5., 5., 2., 100., 0., 0., 100., .5])
    summary = diagnostics.contact_stats(data, {'4': 'node1'}, 1, 3)['node1']
    assert summary['mean_normal_N'] == 5. and summary['median_shear_ratio'] == .4
    assert summary['median_tangent_speed_mm_s'] == 100.


def test_housing_gap_transforms_vertical_and_horizontal_cylinder():
    from itertools import product
    vertices = np.array(list(product([-.01, .01], [-.02, .02], [-.035, .035])))
    poses = np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1))
    cylinder = poses.copy()
    cylinder[0, 1] = .12
    cylinder[1, 2] = .12
    cylinder[1, 3:5] = np.sqrt(.5)
    gap, axial = audit.housing(vertices, poses, cylinder, 90.)
    np.testing.assert_allclose(gap, [10., -5.], atol=1e-8)
    np.testing.assert_allclose(axial, [35., 20.])


def test_equilibrium_distinguishes_two_node_seat_from_one_contact_shear():
    a = balance.equilibrium(170, -55., 24.)
    b = balance.equilibrium(175, -55., 24.)
    assert min(a['proximal_N']) > 0 > min(b['proximal_N'])
    assert a['housing_gap_mm'] > b['housing_gap_mm'] > 0
    np.testing.assert_allclose(a['q_actual_deg'], [-52.26, -140.78], atol=.02)
    assert a['q_command_deg'][1] == pytest.approx(-146.31, abs=.02)
    weak, firm = [balance.equilibrium(175, -39., load, 24.) for load in (2., 4.)]
    assert weak['shear_N'] < firm['shear_N']
    assert .5 > weak['shear_N']/2 > firm['shear_N']/4
    for row in (weak, firm):
        assert row['housing_gap_mm'] > 20
        assert 79 < row['jaw_span_mm'] < 139
    with pytest.raises(ValueError, match='node1'):
        balance.equilibrium(175, -39., 4., 1.)


@pytest.mark.skipif(not shutil.which('node'), reason='Mapper needs Node.js')
def test_slow_motion_matched_approach_and_settled_end(d150_kernel):
    kernel = d150_kernel
    with np.load(OLD/'bank/d150.npz', allow_pickle=False) as data:
        source = data['paths'][1]
    options = balance.candidates(175, source, kernel, [0., 1., 0.], [-40.5, -140.97514587562608])
    assert len(options) == 8
    for q in options.values():
        np.testing.assert_array_equal(q[:823], options['fixed_2N'][:823])
        np.testing.assert_array_equal(q[:, :2], options['fixed_2N'][:, :2])
        assert lift.validate(q) is q
    for key, delta in [('feed', 0.), ('follow', -6.), ('sweep', -11.)]:
        q = options[key+'_4N']
        residual = q-options['feed_4N']
        assert np.rad2deg(residual[-1, 2])*5 == pytest.approx(delta)
        np.testing.assert_array_equal(residual[:1021], 0.)


def test_seat_solves_for_three_normal_reactions_and_identifies_unloaded_jaw():
    # Calibrated D175 endpoint. This check has no simulator acceptance role.
    predicted = seat.saddle(175., -10., .393)
    np.testing.assert_allclose(predicted['q_command_deg'], [-10., -149.64654], atol=.001)
    np.testing.assert_allclose(predicted['q_actual_deg'], [-8.136, -149.792], atol=.005)
    assert min(predicted['proximal_N']) > 0
    np.testing.assert_allclose(np.sum(predicted['forces_N'], axis=0), [0., .3*9.81], atol=1e-9)
    assert predicted['jaw_span_mm'] > 139.
    assert abs(predicted['tangent_residual_mm']) < 1e-6
    # At this D185 command the gripper cannot reach the load in the ideal seat.
    assert seat.saddle(185., -10., .001)['q_command_deg'][1] < -145.983
    assert min(seat.saddle(250., -10., .393)['proximal_N']) < 0
    assert min(seat.saddle(250., -5., .14)['proximal_N']) > 0
    with pytest.raises(ValueError):
        seat.saddle(250., -5., 0.)


def test_pregrip_normal_mismatch_and_axial_weight_are_both_charged():
    for d in [175., 200., 225., 250.]:
        s = wrap.pregrip(d, -25., 8.)
        tangent = np.tan(np.deg2rad(s['normal_offset_deg'])/2)
        assert s['tangential_N']/8 == pytest.approx(tangent)
        assert s['axial_and_planar_mu'] == pytest.approx(np.hypot(tangent, .3*9.81/16))
        assert tangent < s['axial_and_planar_mu'] < .5
        assert 79 < s['jaw_span_mm'] < 139
        assert s['linear_reference_solver_y_mm'] == pytest.approx(103.5+s['center_xz_mm'][0])
    assert wrap.pregrip(250., -25., 3.)['axial_and_planar_mu'] > .5
    assert wrap.pregrip(250., -25., 8.)['q_command_deg'][1] == pytest.approx(-125.197, abs=.01)


def test_real_finite_collision_bars_and_compensated_tangency():
    xy = (-170.69728011156238, 191.0154029088916)
    q = (-35.375, -118.80629479695111)
    unloaded, loaded = [acquire.tangent(250., q, xy, 0., load) for load in (0., 9.)]
    assert unloaded['q_command_deg'][0] < q[0]-.5
    assert loaded['q_command_deg'][1] < unloaded['q_command_deg'][1]-2.
    assert loaded['planar_mu'] < .5
    assembly = balance.roll_clearance.Assembly()
    for s in (unloaded, loaded):
        p = s['nodes_rad']
        pose = dict(j_wedge_node0=p[0], **{f'j_node{i}_node{i+1}': p[i+1] for i in range(9)})
        center = np.array([[xy[1]-103.5, -xy[0]]])
        gaps = {k: balance.roll_clearance.projected_gap(center, assembly.vertices(v, pose)[:, [0,2]], 125.)[0]
                for k,v in assembly.moving.items()}
        assert min(gaps.values()) > -1e-5
        assert abs(gaps['node1']) < 1e-5
        assert abs(gaps['gripper_claw_left']) < 1e-5
        assert abs(gaps['gripper_claw_right']) < 1e-5


def test_no_lift_variants_are_matched_and_hold_the_target():
    q = (-35.375, -118.80629479695111)
    sol = dict(xy_mm=[-170.69728011156238, 191.0154029088916])
    variants = acquire.study(250., None, None, None, None, q, sol)
    assert len(variants) == 8
    for name, path in variants.items():
        assert lift.validate(path) is path
        assert path[360, 2] == pytest.approx(np.deg2rad(50.)/5)
        np.testing.assert_allclose(path[525:,1], -np.pi/2)
        np.testing.assert_allclose(np.diff(path[825:], axis=0), 0.)
        if name.startswith('direct'):
            assert abs(path[-1,0]) < 1e-9
        else:
            assert path[-1,0] < -.017
    for mode in ('direct', 'reserve'):
        sync, low, lead, slow = [variants[mode+'_'+n] for n in ('sync', 'low', 'lead', 'slow')]
        np.testing.assert_array_equal(sync[:706], low[:706])
        np.testing.assert_array_equal(sync[:706], slow[:706])
        np.testing.assert_array_equal(sync[690:], lead[690:])
        np.testing.assert_array_equal(sync[825:], slow[825:])
        assert lead[660,2] < sync[660,2]
        assert sync[765,3] < slow[765,3]


def test_raised_unilateral_contact_limit_and_geometric_recheck():
    data = limits.limits(250., -5.)
    assert data['width_deg'] == pytest.approx(.116, abs=.002)
    edge = data['load_N'][1]
    assert min(seat.saddle(250., -5., edge+.001)['proximal_N']) < 0
    assert min(seat.saddle(250., -5., edge-.001)['proximal_N']) > 0
    gaps = limits.gaps(balance.roll_clearance.Assembly(), 250., data['middle'])
    assert min(gaps['arm_mm'].values()) >= -1e-5
    assert gaps['fixed_swept_lower_bound_mm'] > 30


def test_tilted_force_and_gravity_projection_at_endpoints_and_midpoint():
    for d in [200., 225., 250.]:
        initial = roll.tilted(d, -25., 9., -90.)
        raised = roll.tilted(d, -5., .15, 0.)
        mid = roll.tilted(d, -15., 6., -45.)
        np.testing.assert_allclose(initial['nodes_rad'], wrap.pregrip(d, -25., 9.)['nodes_rad'], atol=1e-9)
        np.testing.assert_allclose(raised['nodes_rad'], seat.saddle(d, -5., .15)['nodes_rad'], atol=1e-9)
        assert raised['signed_shear_N'] == 0.
        assert initial['axial_and_planar_mu'] == pytest.approx(wrap.pregrip(d, -25., 9.)['axial_and_planar_mu'])
        assert mid['axial_total_N'] == pytest.approx(.3*9.81/np.sqrt(2))
        np.testing.assert_allclose(np.sum(mid['forces_N'], axis=0), [0., mid['axial_total_N']], atol=1e-9)
        assert min(mid['proximal_N']) >= -1e-8
        assert mid['axial_and_planar_mu'] < .5


def test_mid_roll_pressure_maximum_and_acquisition_prefix_are_preserved():
    q = (-35.375, -118.80629479695111)
    sol = dict(xy_mm=[-170.69728011156238, 191.0154029088916])
    variants = roll.study(250., None, None, None, None, q, sol)
    control = acquire.study(250., None, None, None, None, q, sol)
    assert len(variants) == 8
    for name, path in variants.items():
        _, mode, option = name.split('_')
        base = 'low' if option == 'gentle' else 'sync'
        assert lift.validate(path) is path
        np.testing.assert_array_equal(path[:780], control[mode+'_'+base][:780])
        np.testing.assert_allclose(path[-1,:2], 0., atol=1e-12)
        np.testing.assert_allclose(np.rad2deg(path[-1,2:])*5, seat.saddle(250., -5., .15)['q_command_deg'])
        assert path[:,3].min() < path[-1,3]


def test_roll_frame_removes_slide_and_keeps_initial_axis_tilt():
    from scipy.spatial.transform import Rotation
    x = np.array([[.30, 0., .51], [.31, 0., .51], [.315, 0., .51]])
    angles = np.deg2rad([.2, 47., 90.])
    rotation = Rotation.from_euler('x', angles)
    orientation = rotation * Rotation.from_euler('y', .11)
    cells = np.column_stack((x+rotation.apply([.1,.14,.04]), np.roll(orientation.as_quat(),1,axis=1)))
    measured = cells.copy()
    measured[1,0] -= .012
    measured[2,1] += .006
    uvw, tilt, rigid = motion.carriage(x, angles-np.pi/2, measured)
    np.testing.assert_allclose(uvw, [[100,140,40], [88,140,40], [100,140,34]], atol=1e-6)
    np.testing.assert_allclose(tilt, 0., atol=2e-6)
    np.testing.assert_allclose(rigid, cells, atol=1e-10)


def test_force_bound_includes_missing_ticks_and_horizontal_demand():
    contacts = np.zeros((2,18))
    contacts[:,5:8] = [[0.,1.,0.], [0.,-1.,0.]]
    contacts[:,11] = 4.
    contacts[:,10] = 1.
    equal = impact.balance(contacts, 2)
    assert equal['zero_horizontal_upper_N'] == 2.
    assert equal['mean_force_N'] == [0.,0.,1.]
    assert equal['active_ticks'] == 1
    contacts[1,11] = 3.
    uneven = impact.balance(contacts, 1)
    assert uneven['zero_horizontal_upper_N'] == pytest.approx(np.sqrt(3.5**2-1.))
    assert impact.balance(contacts[:1], 1)['zero_horizontal_upper_N'] is None
    assert impact.balance(contacts[:0], 1)['zero_horizontal_upper_N'] == 0.


def test_transfer_hold_and_switch_pulse_preserve_the_final_seat():
    q = (-35.375, -118.80629479695111)
    sol = dict(xy_mm=[-170.69728011156238, 191.0154029088916])
    before = transfer.study(250., None, None, None, None, q, sol)
    transient = pulse.study(250., None, None, None, None, q, sol)
    assert len(before) == 8 and len(transient) == 32
    for path in before.values():
        assert lift.validate(path) is path
        np.testing.assert_allclose(path[900:916,:2], np.tile([0.,-np.pi/2],(16,1)), atol=1e-10)
        np.testing.assert_allclose(np.diff(path[900:916], axis=0), 0., atol=1e-10)
    for path in transient.values():
        assert lift.validate(path) is path
        np.testing.assert_allclose(path[-1], before['floor_25_5_0'][-1], atol=1e-10)
    delta = transient['pulse_12_-10_0_0']-transient['pulse_3_-10_0_0']
    np.testing.assert_array_equal(delta[:756], 0.)
    np.testing.assert_array_equal(delta[920:], 0.)
    assert np.rad2deg(delta[800,3])*5 == pytest.approx(-9.)


def test_shallow_transition_follows_measured_pressure_event():
    q = (-35.5625, -124.02129665070396)
    xy = [-161.939952227159, 204.0521976039188]
    comparison = pulse.pulse(225., q, xy, 12., -10, 0., 0.)
    variants = unload.study(225., None, None, None, None, q, dict(xy_mm=xy))
    assert len(variants) == 32
    for name, path in variants.items():
        assert lift.validate(path) is path
        if name.startswith('advance'):
            _, begin, duration, _ = name.split('_')
            np.testing.assert_allclose(path[:int(begin)+1], comparison[:int(begin)+1], atol=1e-12)
            np.testing.assert_array_equal(path[:,:2], comparison[:,:2])
            assert np.rad2deg(path[int(begin)+int(duration), 2])*5 == pytest.approx(-5.)
        np.testing.assert_allclose(path[-1], comparison[-1], atol=1e-12)


def test_d175_acquisition_and_low_slip_at_the_same_support():
    q = (-43.25, -136.)
    xy = (-141., 232.)
    upright = acquire.tangent(175., q, xy, 0., 9.)
    assert min(upright['gaps_mm']) > -1e-5
    with pytest.raises(ValueError, match='upright closure'):
        acquire.tangent(149., q, xy, 0., 9.)
    wide = slip.compare(250., -25.)
    short = slip.compare(250., -5.)
    key = 'combined_slip_lower_estimate_mm'
    assert wide['fine'][key] == pytest.approx(28.535, abs=.02)
    assert abs(wide['fine'][key]-wide['coarse'][key]) < .02
    assert max(wide['fine']['integrated_abs_normal_residual_mm']) < .001
    assert short['fine'][key] < 2.


def test_contact_jacobian_signs_and_near_collinear_suppression():
    rates = np.zeros((1,12))
    rates[0,:4] = [.02, 1., -1., .5]
    # Upright wrap has angular axes -Z. Contact on node0 excludes later hinges.
    total, bend = velocity.velocity(np.array([[50.,70.,10.]]), np.zeros((1,11,3)),
                                    np.array([-np.pi/2]), rates, np.array([0]))
    np.testing.assert_allclose(bend, [[-70.,50.,0.]], atol=1e-12)
    np.testing.assert_allclose(total, [[-50.,40.,70.]], atol=1e-12)
    normals = np.array([[[1.,0.], [0.,1.]], [[1.,0.], [-1.,0.]]])
    links = np.array([[[4.,2.], [8.,6.]], [[0.,0.], [0.,0.]]])
    center, residual = velocity.center_velocity(normals, links)
    np.testing.assert_allclose(center[0], [4.,6.])
    assert residual[0] == 0.
    assert np.isnan(center[1]).all() and np.isnan(residual[1])


def test_local_rate_ratio_cancels_spin_difference_for_the_active_pair():
    normal = np.array([[[.1,.9], [-.5,-.8]]])
    v3 = np.array([[[2.,3.], [1.,5.]]])
    v4 = np.array([[[0.,0.], [3.,1.]]])
    law = noslip.tangent_law(normal, v3, v4)
    links = v3+v4*law['dq4_dq3'][0]
    center, residual = velocity.center_velocity(normal, links)
    np.testing.assert_allclose(center[:,0], law['rolling_dx_dq3'])
    np.testing.assert_allclose(residual, 0., atol=1e-10)


def test_node2_rolling_branch_matches_mechanical_shapes_and_refines():
    states = track.branch(250., -25.)
    fine = track.branch(250., -25., steps=36)
    np.testing.assert_allclose(states[-1]['center_xz_mm'], fine[-1]['center_xz_mm'], atol=.001)
    assert states[-1]['spans_mm'][0] > states[0]['spans_mm'][0]+8.
    assert max(abs(s['constraint_error_mm']) for s in states) < 1e-5
    assert max(s['axial_and_planar_mu'] for s in states) == pytest.approx(.492, abs=.001)
    assembly = balance.roll_clearance.Assembly()
    for s in states:
        gaps = limits.gaps(assembly, 250., s)
        assert gaps['fixed_swept_lower_bound_mm'] > 23.
        assert min(gaps['arm_mm'].values()) >= -1e-5
        assert abs(gaps['arm_mm']['node2']) < 1e-5
        assert abs(gaps['arm_mm']['gripper_claw_right']) < 1e-5


def test_tracking_controls_share_acquisition_and_transition():
    q = (-35.375, -118.80629479695111)
    xy = (-170.69728011156238, 191.0154029088916)
    original = pulse.pulse(250., q, xy, 12., -10, 0., 0.)
    end = track.track(250., original)
    alternate = track.track(250., original, endpoint=False)
    np.testing.assert_array_equal(end[:791], original[:791])
    np.testing.assert_array_equal(end[:951], alternate[:951])
    np.testing.assert_array_equal(end[:,:2], original[:,:2])
    np.testing.assert_allclose(end[-1], original[-1], atol=1e-12)


def test_reach_controls_keep_measured_pose_fixed_and_preserve_roll():
    q = (-35.375, -118.80629479695111)
    xy = (-170.69728011156238, 191.0154029088916)
    original = pulse.pulse(250., q, xy, 12., -10, 0., 0.)
    variants = reach.study(250., None, None, None, None, q, dict(xy_mm=list(xy)))
    assert len(variants) == 24
    np.testing.assert_allclose(variants['reach_0_0_0_12'], original, atol=1e-12)
    for path in variants.values():
        assert lift.validate(path) is path
        np.testing.assert_array_equal(path[:, 1], original[:, 1])
        np.testing.assert_allclose(path[-1], original[-1], atol=1e-12)
    shifted = variants['reach_4_1_20_12']
    assert shifted[690, 0]-original[690, 0] == pytest.approx(-.02)
    assert shifted[745, 0] == pytest.approx(original[745, 0])
    assert shifted[660, 2] == pytest.approx(shifted[690, 2])


def test_edge_projection_includes_tilt_and_is_distinct_from_contact():
    grip = np.array([[0., 0., 0., 1., 0., 0., 0.]])
    half = np.pi/8.
    cylinder = np.array([[0., .002, -.090, np.cos(half), np.sin(half), 0., 0.]])
    point = np.array([[0., 3., -88.]])
    contact, projection = edge.station(grip, cylinder, point)
    assert contact[0] == pytest.approx(88.)
    assert projection[0] == pytest.approx(91.)


def test_chord_moment_bound_uses_actual_contact_spacing():
    near = np.array([True, True, False, False])
    hits = np.zeros((4, 18))
    hits[:, 3] = [-100., -100., 100., 100.]
    hits[:, 4] = [-10., 10., -10., 10.]
    hits[:, 6] = [1., 1., -1., -1.]
    hits[:, 11] = 5.
    c = np.array([30., 0., 0.])
    assert edge.friction_floor(hits, near, c) == pytest.approx(.3*9.81*30./(4*5*10))
    assert edge.friction_floor(hits, near, c, 2.) == pytest.approx(.3*9.81*30./(4*10*10))
    hits[:, 4] = 0.
    assert np.isinf(edge.friction_floor(hits, near, c))
    hits[:, 6] *= .8
    hits[:, 5] = -.6
    assert edge.friction_floor(hits, near, np.zeros(3)) == pytest.approx(.75)


def test_flatter_supports_keep_both_corners_and_recheck_real_geometry():
    assembly = balance.roll_clearance.Assembly()
    for q3 in (-3., 0., 3., 6.):
        target = seat.saddle(215., q3, .15)
        assert min(target['proximal_N']) > 0
        check = limits.gaps(assembly, 215., target)
        assert min(check['arm_mm'].values()) > -1e-5
        assert check['fixed_swept_lower_bound_mm'] > 40.
    assert limits.limits(215., 6.)['load_N'][1] == pytest.approx(.817, abs=.001)
    with pytest.raises(ValueError, match='shallow'):
        seat.saddle(215., 7., .15)


def test_transfer_stays_upright_then_joins_verified_command_knots():
    q = [-19., -128.90428581693763]
    xy = [-158.41113891169056, 233.98915783953248]
    target = [-57.5, -113.76116357266903]
    position = [-165.00660662855492, 176.26251372732287]
    catch = lerp.command(225., target, position, lerp.PARAMS)
    for opening in (0., .35, 1.):
        path = lerp.transfer(225., q, xy, target, position, pressure=7.,
                             duration=200, bow=3., opening=opening)
        assert lift.validate(path) is path
        np.testing.assert_allclose(path[765:1001, 1], -np.pi/2, atol=1e-12)
        np.testing.assert_allclose(path[765:1001, 0], -.012862, atol=1e-12)
        np.testing.assert_array_equal(path[1032:], catch[675:1644])
        if opening == 1.:
            np.testing.assert_array_equal(path[1000:], catch[643:1644])


def test_roll_braking_preserves_other_commands_and_exact_zero_endpoint():
    q = (-35.5625, -124.02129665070396)
    xy = [-161.939952227159, 204.0521976039188]
    paths = ease.study(225., None, None, None, None, q, dict(xy_mm=xy))
    assert len(paths) == 32
    for name, path in paths.items():
        ref = paths[name.rsplit('_', 1)[0]+'_direct']
        assert lift.validate(path) is path
        np.testing.assert_array_equal(path[:, [0, 2, 3]], ref[:, [0, 2, 3]])
        assert np.all(path[1300:, 1] == 0.)
        if name.endswith('_pause'):
            assert np.count_nonzero(np.isclose(path[:, 1], np.deg2rad(-2.5))) >= 70


def test_late_edge_uses_arm_local_y_and_excludes_lost_contacts():
    poses = np.zeros((1010, 7))
    samples = np.zeros((1010, 19))
    samples[:, 3] = 1.
    samples[:, 2] = .045
    roll = np.zeros(len(samples))
    roll[1002:] = -np.pi/2.
    contact = np.zeros((1, 18))
    contact[0, [0, 1, 3, 11]] = [1002, 34, -44., 3.]
    stats = late.describe(poses, samples, roll, contact, {'34': 'node1'})
    assert stats['first_late_edge_tick'] == 1002
    snapshot = stats['snapshots'][-1]
    assert snapshot['gripper'] is None
    assert snapshot['lower']['normal_N'] == pytest.approx(.6)
    assert snapshot['lower']['weighted_y_mm'] == pytest.approx(-44.)


def test_initial_inclination_and_loaded_pressure_are_separate():
    q = [-36.375, -130.375]
    sol = dict(xy_mm=[-152.90032485, 213.97390769])
    first = lean.study(200., None, None, None, None, q, sol)
    controls = bearing.study(200., None, None, None, None, q, sol)
    assert len(first) == 31 and len(controls) == 38
    for path in first.values():
        assert lift.validate(path) is path
        np.testing.assert_array_equal(path[:526], first['original'][:526])
        np.testing.assert_array_equal(path[930:], first['original'][930:])
    np.testing.assert_array_equal(first['lean_6_1_665'], controls['inclined'])
    assert np.rad2deg(controls['inclined'][690, 1]) == pytest.approx(-84.)
    for name, path in controls.items():
        if name.startswith('bearing'):
            _, angle, q3, extra, begin = name.split('_')
            ref = controls['original' if angle == '0' else 'inclined']
            np.testing.assert_array_equal(path[:, :2], ref[:, :2])
            np.testing.assert_array_equal(path[:min(int(begin), 860)], ref[:min(int(begin), 860)])
            target = seat.saddle(200., float(q3), .15)['q_command_deg']
            np.testing.assert_allclose(np.rad2deg(path[-1, 2:])*5., np.subtract(target, [0., float(extra)]))


def test_spatial_solution_balances_moments_and_brackets_circular_cone():
    inner = spatial.capacity(200., -5., y_mm=-62.)
    outer = spatial.capacity(200., -5., y_mm=-62., outer=True)
    assert .41 < outer['distal_N'] <= inner['distal_N'] < .43
    assert spatial.capacity(200., -5., load=.15)['y_mm'] > -52.
    assert spatial.capacity(200., -5., load=.50)['y_mm'] < -64.
    force = np.array(inner['reactions_N'])
    lever = np.subtract(inner['points_mm'], [0., -62., 0.])
    np.testing.assert_allclose(force.sum(axis=0), [0., 0., spatial.WEIGHT], atol=1e-8)
    np.testing.assert_allclose(np.cross(lever, force).sum(axis=0), 0., atol=1e-8)
    fn, ft, fa = np.transpose(inner['normal_and_shear_N'])
    assert np.all(fn >= 0.) and np.all(np.hypot(ft, fa) <= .5*fn+1e-9)
    with pytest.raises(ValueError, match='positive load'):
        spatial.capacity(200., -5., load=.15, y_mm=-62.)


def test_deeper_approach_is_preserved_across_pressure_profiles():
    study = deep.factory([-41., -115.74740933])
    paths = study(250., None, None, None, None, [-35.375, -118.8062948],
                  {'xy_mm': [-170.69728011, 191.01540291]})
    assert len(paths) == 36
    for name, path in paths.items():
        assert lift.validate(path) is path
        base, extra = name.rsplit('_', 1)
        reference = paths[base+'_0']
        np.testing.assert_array_equal(path[:1051], reference[:1051])
        np.testing.assert_array_equal(path[1195:], reference[1195:])
        assert 5.*np.rad2deg(reference[1120, 3]-path[1120, 3]) == pytest.approx(float(extra))


def test_drain_resolves_axial_gravity_limit_and_body_motion():
    # Upright arm, Y directed down, frozen object held by two vertical
    # shear components at opposite contacts. Accelerate only the arm.
    arm = np.zeros((10, 7))
    arm[:, 3:5] = [np.sqrt(.5), -np.sqrt(.5)]
    arm[:, 2] = .5*(np.arange(10)*.01)**2
    obj = np.zeros((10, 12))
    obj[:, 3] = 1.
    hits = np.zeros((20, 18))
    hits[:, 0] = np.repeat(np.arange(10), 2)
    hits[::2, 5], hits[1::2, 5] = 1., -1.
    hits[:, 8] = 3.*hits[:, 5]
    hits[:, 10] = .3*9.81/2.
    hits[:, 11] = 3.
    values = drain.project(arm, obj, hits, hits[:, 5] > 0)
    report = drain.window(values, 1, 9)
    assert report['gravity_N'] == pytest.approx(2.943)
    assert report['shear_limit_N'] == pytest.approx(3.)
    assert report['actual_shear_N'] == pytest.approx(-2.943)
    assert report['moving_frame_N'] == pytest.approx(.3)
    assert report['holding_shear_N'] == pytest.approx(3.243)
    assert report['residual_N'] == pytest.approx(0., abs=1e-8)


def test_drop_timing_and_return_follow_changing_elbow():
    target = dict(q_deg=[-57.5, -113.76116357266903],
                  solutions=[dict(xy_mm=[-165.00660662855492, 176.26251372732287])])
    q = [-35.5625, -124.02129665]
    sol = dict(xy_mm=[-161.93995223, 204.0521976])
    paths = dip.factory(target)(225., None, None, None, None, q, sol)
    assert len(paths) == 13
    original = paths['original']
    assert dip.event_tick() == 1137
    assert dip.excess(225., original, 1137) == pytest.approx(4.777, abs=.001)
    for name, path in paths.items():
        if name == 'original':
            continue
        _, t, offset, support = name.split('_')
        t = int(t)
        np.testing.assert_array_equal(path[:, :3], original[:, :3])
        np.testing.assert_array_equal(path[:t-55], original[:t-55])
        delta = np.rad2deg(path[:, 3]-original[:, 3])*5.
        assert delta[t] == pytest.approx(dip.excess(225., original, t)+float(offset))
        assert delta[t] > delta[t+24] > 0.
        assert delta[-1] == pytest.approx(-float(support))
    np.testing.assert_array_equal(deeper.hold(original, 4., 1145), deep.transient(original, 4.))
    delayed = deeper.hold(original, 7., 1185)
    np.testing.assert_array_equal(delayed[1235:], original[1235:])


def test_entry_advance_precedes_first_observed_plate_collision():
    trial = entry.factory({'q_deg': [-41., -115.74740933]})
    paths = trial(250., None, None, None, None, [-35.375, -118.8062948],
                  {'xy_mm': [-170.69728011, 191.01540291]})
    assert len(paths) == 36
    for path in paths.values():
        assert lift.validate(path) is path
    ref = paths['entry_197_3_0.35_0_0']
    both = paths['entry_197_3_0.35_10_25']
    np.testing.assert_array_equal(both[:966], ref[:966])
    np.testing.assert_array_equal(both[1095:], ref[1095:])
    np.testing.assert_array_equal(both[:, 1:3], ref[:, 1:3])
    assert both[1020, 0] == pytest.approx(ref[1045, 0])
    assert both[1020, 3] == pytest.approx(ref[1030, 3])


def test_catch_changes_only_roll_and_proximal_timing_after_reopening():
    target = dict(q_deg=[-57.5, -113.76116357266903],
                  solutions=[dict(xy_mm=[-165.00660662855492, 176.26251372732287])])
    q = [-35.5625, -124.02129665]
    xy = [-161.93995223, 204.0521976]
    paths = catch.factory(target)(225., None, None, None, None, q, dict(xy_mm=xy))
    assert len(paths) == 36
    baseline = lerp.transfer(225., q, xy, target['q_deg'], target['solutions'][0]['xy_mm'],
                              pressure=3., duration=200, bow=0., opening=.35)
    np.testing.assert_array_equal(paths['catch_0.35_0_0'], baseline)
    for name, path in paths.items():
        _, opening, angle, advance = name.split('_')
        reference = paths[f'catch_{opening}_0_0']
        assert lift.validate(path) is path
        np.testing.assert_array_equal(path[:966], baseline[:966])
        np.testing.assert_array_equal(path[1210:], baseline[1210:])
        np.testing.assert_array_equal(path[:, [0, 3]], reference[:, [0, 3]])
        np.testing.assert_array_equal(path[:1046, 2], reference[:1046, 2])
        np.testing.assert_array_equal(path[1100:, 1], reference[1100:, 1])
        assert np.rad2deg(path[1000, 1]) == pytest.approx(-90.+float(angle))
        assert path[1137, 2] == reference[1137+int(advance), 2]
    with pytest.raises(ValueError, match='Outside'):
        catch.catch(baseline, 10., 0.)


def test_braking_load_recovers_static_case_and_increases_with_overhang():
    for outer in (False, True):
        static = spatial.capacity(225., -3., y_mm=-60., outer=outer)
        value = braking.required_load(225., -3., -60., 0., 0., 0., outer=outer)
        assert value == pytest.approx(static['distal_N'])
    params = (225., -3., -55.65, 3.45, .565, -3.346)
    lower = braking.required_load(*params, outer=True)
    upper = braking.required_load(*params)
    assert 2.4 < lower <= upper < 2.6
    assert braking.required_load(225., -3., -35., *params[3:]) < lower
    assert braking.required_load(*params[:5], -1.) < lower


def test_pressure_extrapolation_requires_compressive_branch():
    openings = np.array([1., 1.5, 2., 3.])
    fit = braking.fit(openings, 14.4-3.24*openings, 35.76)
    assert fit['detach_deg'] == pytest.approx(14.4/3.24)
    assert fit['threshold_deg'] == pytest.approx(4.28, abs=.01)
    assert fit['max_residual_N'] < 1e-10
    with pytest.raises(ValueError, match='loaded samples'):
        braking.fit(openings, [11., 8., 7., 0.], 35.76)
    with pytest.raises(ValueError, match='unloading slope'):
        braking.fit(openings, openings, 35.76)


@pytest.mark.parametrize('d, q, xy', [
    (175., [-43.25, -136.01213267043764], [-146.18094107703374, 215.9019467112351]),
    (180., [-41.875, -135.05710175817632], [-146.73178140436727, 214.02850958976722]),
    (185., [-40.5, -134.03587605405102], [-147.7076956774588, 212.8214485780249]),
])
def test_cusp_preserves_contact_target_and_isolates_release(d, q, xy):
    paths = cusp.study(d, None, None, None, None, q, dict(xy_mm=xy))
    assert len(paths) == 44
    angle = 5.*np.rad2deg(paths['cusp_q40_0_0'][765, 2])
    assert angle == pytest.approx(-40., abs=1.e-8)
    for key, path in paths.items():
        _, width, when, degrees = key.split('_')
        base = paths[f'cusp_{width}_0_0']
        assert lift.validate(path) is path
        np.testing.assert_array_equal(path[:, :3], base[:, :3])
        np.testing.assert_array_equal(path[:859], base[:859])
        delta = 5.*np.rad2deg(path[914, 3]-base[914, 3])
        assert delta == pytest.approx(float(degrees))
        end = 947 if when == '925' else 995
        np.testing.assert_array_equal(path[end:], base[end:])


def test_glide_puts_q3_over_the_corners_before_horizontal():
    target = dict(q_deg=[-57.5, -113.76116357266903],
                  solutions=[dict(xy_mm=[-165.00660662855492, 176.26251372732287])])
    q = [-35.5625, -124.02129665]
    xy = [-161.93995223, 204.0521976]
    paths = glide.factory(target)(225., None, None, None, None, q, dict(xy_mm=xy))
    assert len(paths) == 51
    base = paths['glide_direct_0_0']
    for name, path in paths.items():
        _, mode, lag, relief = name.split('_')
        lag = int(lag)
        assert lift.validate(path) is path
        np.testing.assert_array_equal(path[:1061], base[:1061])
        np.testing.assert_array_equal(path[:, 0], base[:, 0])
        np.testing.assert_array_equal(path[:1176, 2], base[:1176, 2])
        np.testing.assert_array_equal(path[1500:], base[1500:])
        assert path[1175, 1] == paths[f'glide_{mode}_0_0'][1175-lag, 1]
        assert np.rad2deg(path[1175, 3]-base[1175, 3])*5. == pytest.approx(float(relief))
        assert np.all(np.diff(path[1060:, 1]) >= -1.e-12)
        if mode != 'direct':
            np.testing.assert_allclose(np.rad2deg(path[1209+lag:1249+lag, 1]), -8.)
        if mode == 'raise':
            assert np.rad2deg(path[1245+lag, 2])*5. == pytest.approx(-7.)
    with pytest.raises(ValueError, match='landing'):
        glide.finish(225., base, 'unknown')


@pytest.mark.parametrize('d', [220., 225.])
def test_transition_preserves_both_approaches_and_earliest_glide(d):
    q, xy = transition.ENDPOINTS[d]
    args = (d, None, None, None, None, q, dict(xy_mm=xy))
    group = transition.study(*args)
    assert len(group) == 50
    target = dict(q_deg=q, solutions=[dict(xy_mm=xy)])
    if d == 220.:
        original = glide.factory(target)(*args)['glide_pause_32_-0.6']
        np.testing.assert_array_equal(group['transition_aim_32_-0.6'], original)
    for lock, mode in ((False, 'aim'), (True, 'common')):
        start = glide.upright(d, q, xy, target, lock=lock)
        for key, path in group.items():
            _, tag, lag, amount = key.split('_')
            if tag != mode:
                continue
            assert lift.validate(path) is path
            np.testing.assert_array_equal(start[:1061], path[:1061])
            assert path[1175, 1] == start[1175-int(lag), 1]
            assert np.rad2deg(path[1175, 3]-start[1175, 3])*5. == pytest.approx(float(amount))
