"""Diameter physics contract, including scalar/batched parity on solved frames."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.simulation.hold_evaluation import HoldEvaluation
from elesim_sim.simulation.model_frames import neutral_frame
from workbench.research.experiments.hug_diameter import physics
from workbench.research.experiments.mobile_manipulation.d100_body import BodyMonitor
from workbench.research.experiments.mobile_manipulation.d100_offsets import JOINT_CHECKS, evaluate, joint_checks


URDF = Path('payload/data/models/assemblies/zed-mini/robot.physics.urdf')
REFERENCE = json.loads((physics.POLICY/'manifest.json').read_text())


def test_density_inertia_and_loaded_model():
    assert physics.digest(URDF) == REFERENCE['required_physics']['model_sha256']
    small, large = physics.Cylinder(), physics.Cylinder(150)
    assert small.radius_m == .05
    assert small.density == pytest.approx(.3/(np.pi*.05**2*1.1))
    assert large.density*2.25 == pytest.approx(small.density)
    assert large.inertia_kg_m2[2] == pytest.approx(2.25*small.inertia_kg_m2[2])
    assert large.inertia_kg_m2[0] == pytest.approx(.3*(3*.075**2+1.1**2)/12)
    for invalid in [np.nan, np.inf, 0, -1]:
        with pytest.raises(ValueError):
            physics.Cylinder(invalid)
        with pytest.raises(ValueError):
            HoldEvaluation(radius_m=invalid)


def test_d100_original_anchors_budget_and_motor_degrees(tmp_path):
    inputs = tmp_path/'anchors.npz'
    with np.load(physics.POLICY/'anchors.npz') as original:
        commands = original['commands']
    q = np.pad(commands, ((0, 0), (0, 2001-commands.shape[1]), (0, 0)), mode='edge')
    xy = np.array([a['xy_mm'] for a in REFERENCE['anchors']])
    np.savez(inputs, diameter_mm=100, commands=q, xy_mm=xy, measured_xy_mm=xy+1.)
    cylinder, rows, loaded = physics.load_cases(inputs, REFERENCE)
    assert cylinder.radius_m == .05
    np.testing.assert_array_equal(loaded, q)
    assert rows[1]['xy_mm'] == xy[1].tolist()
    assert rows[1]['measured_xy_mm'] == (xy[1]+1.).tolist()
    for path in loaded:
        m = physics.motor_metrics(path)
        expected = abs(np.diff(path, axis=0)).sum(0)*[2000, 360/np.pi, 900/np.pi, 900/np.pi]
        np.testing.assert_allclose(m['motor_travel_deg'], expected)
        assert m['motor_travel_deg'][0] == pytest.approx(240., abs=1e-4)


@pytest.mark.parametrize('defect,reason', [
    ('mixed', 'scalar'), ('missing', 'finite'), ('nan', 'finite'), ('home', 'Home'),
    ('slew', 'slew'), ('travel', 'travel'), ('range', 'joint limits')])
def test_reject_bad_batches_before_genesis(tmp_path, defect, reason):
    q = np.tile(REFERENCE['home'], (1, 2001, 1))
    diameter = 150.
    if defect == 'mixed':
        diameter = np.asarray([100., 150.])
    elif defect == 'missing':
        q = q[:, :-1]
    elif defect == 'nan':
        q[0, 80, 0] = np.nan
    elif defect == 'home':
        q[:, :, 0] = 0.
    elif defect == 'slew':
        q[0, 50, 2] = 0.
    elif defect == 'travel':
        q[0, 1::2, 0] += .0002
    elif defect == 'range':
        q[0, 100, 0] = -.14
    inputs = tmp_path/'bad.npz'
    np.savez(inputs, diameter_mm=diameter, commands=q, xy_mm=[[0., 0.]])
    with pytest.raises(ValueError, match=reason):
        physics.load_cases(inputs, REFERENCE)


def test_initial_gap_keeps_separate_geometry_and_finds_edge_not_just_vertex():
    vertices = np.array([[0., 0.], [1., 1.], [1., 0.], [0., 1.], [1., 0.]])
    xy = np.array([[1.06, .5], [1.04, .5], [.1, .1], [1.03, 1.04]])
    np.testing.assert_allclose(physics.projected_gap(xy, vertices, .05), [.01, -.01, -.15, 0.], atol=1e-12)


def test_free_body_reference_uses_measured_axis_and_freezes_first_stop():
    start = np.zeros((1, 3)), np.eye(3)[None]
    rows = [dict(xy_mm=[-130., 200.], measured_xy_mm=[-100., 206.])]
    m = BodyMonitor(start, np.eye(4), rows, 144.5)
    np.testing.assert_allclose(m.axis, [[.0615, .100]])
    for tick, dx in enumerate((.003, .0031, .015, .10)):
        m.sample(tick, (np.array([[dx, 0., 0.]]), start[1]), np.array([tick < 3]))
    m.report(rows)
    assert rows[0]['body_stop_tick'] == 1
    assert rows[0]['peak_translation_mm'] == pytest.approx(15.)
    assert rows[0]['stop_translation_mm'] == pytest.approx(3.1)


def _topology(radius):
    names = ['camera', 'node0', 'gripper_base', 'node9', 'node5']
    robot = SimpleNamespace(links=[SimpleNamespace(name=name, idx=1+i, idx_local=i)
                                   for i, name in enumerate(names)])
    obj = SimpleNamespace(links=[SimpleNamespace(idx=6)])
    ev = HoldEvaluation(radius_m=radius)
    ev.reset('test')
    ev._prepare_topology(robot, obj)
    return ev, robot, obj


def test_horizontal_clearance_cannot_reuse_d100_radius():
    for radius, expected in ((.05, .03), (.075, .005)):
        ev, robot, obj = _topology(radius)
        positions = np.zeros((len(robot.links), 3))
        positions[0, 2] = .08
        quats = np.tile([1., 0., 0., 0.], (len(robot.links), 1))
        pose = np.array([1., 1., 0., 0.])/np.sqrt(2.)
        fields = positions, quats, np.array([0., 0., .08]), pose
        empty = dict(valid_mask=np.empty(0, bool), link_a=np.empty(0, int), link_b=np.empty(0, int),
                     normal=np.empty((0, 3)), position=np.empty((0, 3)), force_a=np.empty((0, 3)))
        q = [0., 0., -.3, -.3]
        result = ev.sample(robot, obj, q, q, .01, dict.fromkeys(ev.joint_names, 0.), (fields, (empty, empty)))
        assert result['clearance_m'] == pytest.approx(expected)
        assert result['hold_s'] == (.01 if radius == .05 else 0.)


@pytest.fixture
def cpu_torch():
    torch = pytest.importorskip('torch')
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(previous)


def test_joint_flags_match_scalar_and_do_not_use_post_stop_samples(cpu_torch):
    torch = cpu_torch
    q = torch.zeros((len(JOINT_CHECKS), 12))
    q[0, 0] = float('nan')
    q[1, 0], q[2, 0], q[3, 1] = -.134, .004, 1.61
    q[4, 2:7], q[5, 7:] = -.66, .66
    q[6, 2], q[7, -1] = -.051, .051
    actual, spread, flags = joint_checks(q)
    np.testing.assert_array_equal(flags.numpy(), np.eye(len(JOINT_CHECKS), dtype=bool))
    ev, robot, obj = _topology(.0625)
    empty = dict(valid_mask=np.empty(0, bool), link_a=np.empty(0, int), link_b=np.empty(0, int),
                 normal=np.empty((0, 3)), position=np.empty((0, 3)), force_a=np.empty((0, 3)))
    for lane in range(len(q)):
        joints = dict(zip(ev.joint_names, q[lane].numpy(), strict=True))
        assert ev._physical_fault(robot, obj, joints, empty)
    history = np.zeros((3, 30))
    history[1, :12] = q[-1].numpy()
    history[1, 12:14] = spread[-1].numpy()
    history[1, 14:18] = actual[-1].numpy()
    history[1, 18:26] = flags[-1].numpy()
    history[2] = 1.
    row = dict(tick=1, joint_fault=True)
    physics.summarize_joints(row, history)
    assert row['joint_fault_flags']['spread2']
    assert row['terminal_q'][-1] == pytest.approx(.051)
    assert row['max_spread_rad'] == pytest.approx([0., .051])
    assert row['max_spread_tick'] == [0, 1]
    assert not any(row['tracking_fault'])


def test_batched_contacts_verdict_timing_and_trace(tmp_path, cpu_torch):
    torch = cpu_torch
    # Same normals, different physical gates. Simultaneous tracking violations
    # exercise scalar precedence for success, physical fault and final timeout.
    n, steps = 4, 500
    ev, robot, obj = _topology(.075)
    cylinder = physics.Cylinder(150)
    scene = SimpleNamespace(step=lambda: None)
    floor = SimpleNamespace(links=[SimpleNamespace(idx=0)])
    positions = np.array([[0., 0., .08]]+[[0., 0., 0.]]*4)
    robot.get_links_pos = lambda: torch.tensor(positions, dtype=torch.float32).repeat(n, 1, 1)
    robot.get_links_quat = lambda: torch.tensor([1., 0., 0., 0.]).repeat(n, len(robot.links), 1)
    robot.control_dofs_position = lambda *a, **kw: None
    targets = torch.tensor([0., 0.]+[-.3]*10+[0., 0.]).repeat(steps, n, 1)
    actual = targets[0, :, :12].clone()
    robot.get_dofs_position = lambda **kw: actual
    targets[-1, 0, 1] = targets[0, 1, 1] = .13
    targets[-1, 3, 0] = -.01
    xyz = torch.tensor([[0., 0., .61], [0., 0., .61], [0., 0., .08], [0., 0., .61]])
    obj.get_pos = lambda: xyz
    obj.get_quat = lambda: torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.], [.5**.5, .5**.5, 0., 0.],
                                         [1., 0., 0., 0.]])
    robot.geoms = [SimpleNamespace(n_verts=3, link=robot.links[1])]
    robot.get_verts = lambda: torch.tensor([[0., .1, .5], [.1, .1, .5], [0., .2, .5]]).repeat(n, 1, 1)
    obj.get_mass = lambda: torch.tensor(.3)
    obj.set_mass = lambda mass: None
    obj.get_links_inertia = lambda: torch.diag(torch.tensor(cylinder.inertia_kg_m2))[None]
    frames = {name: neutral_frame(URDF, name) for name in ('camera', 'node9')}
    from elesim_sim.simulation.contact_metrics import camera_side_axes_from_frames
    normal = torch.tensor(camera_side_axes_from_frames(frames)['node0'], dtype=torch.float32)
    contacts = dict(link_a=torch.tensor([[2, 6, 0]]).repeat(n, 1), link_b=torch.tensor([[6, 5, 5]]).repeat(n, 1),
                    valid_mask=torch.tensor([[True, True, False]]).repeat(n, 1),
                    position=(-.03*normal).repeat(n, 3, 1), force_a=normal.repeat(n, 3, 1),
                    normal=torch.stack((normal, -normal, normal)).repeat(n, 1, 1),
                    penetration=torch.tensor([[.005, 0., 1.], [.0051, 0., 0.], [0., 0., 0.], [0., 0., 0.]]))
    robot.get_contacts = obj.get_contacts = lambda **kw: contacts
    rows = [dict(index=i, diameter_mm=150.) for i in range(n)]
    trace = tmp_path/'trace.npz'
    d = physics.Diagnostics(np.tile([0., 0., -.3, -.3], (n, steps, 1)), trace=trace)
    d.verify_object(obj, cylinder)
    d.start(robot, xyz.numpy(), targets.device, ev)
    evaluate(scene, robot, obj, floor, range(14), targets, rows, np.zeros(n), URDF, ev,
             cylinder=cylinder, diagnostics=d)
    assert [r['reason'] for r in rows] == ['success', 'physical_fault', 'timeout', 'timeout']
    assert rows[0]['grasp_tick'] == 19 and rows[0]['tick'] == 499
    assert rows[0]['hold_s'] == 5. and rows[0]['lift']
    assert rows[0]['max_penetration_mm'] == pytest.approx(5.)
    assert rows[0]['initial_gap_mm'] == pytest.approx(25.)
    assert rows[1]['fault_links'] == ['node0', 'cylinder']
    assert rows[1]['tick'] == 0 and not rows[1]['grasp']
    assert rows[2]['grasp'] and not rows[2]['lift']
    assert rows[2]['clearance_mm'] == pytest.approx(5., abs=.001)
    assert rows[3]['tracking_fault'] == [True, False, False, False]
    assert rows[3]['best_hold_s'] == pytest.approx(4.99) and rows[3]['hold_s'] == 0.
    with np.load(trace) as data:
        assert data['poses'].shape == (n, 125, 5, 7)
        assert data['q'].shape == (n, 125, 12)
        assert data['valid'].sum(axis=1).tolist() == [125, 1, 125, 125]
