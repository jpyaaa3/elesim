"""Mounted cuRobo integration, with CPU geometry checks independent of CUDA."""
import hashlib
from pathlib import Path
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.arm_trajectory import _curobo_worker_process
from elesim_pilot.robot.arm.curobo import CuRoboError, CuRoboPlanner, _world_with_target_sphere
from elesim_pilot.robot.arm.go2_world import (
    BODY_MAX, BODY_MIN, BODY_NAMES, FLOOR, BodyQueries, body_world, floor_world,
)
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision

MODEL = Path(__file__).resolve().parents[4]/'payload/data/models/planning/zed-mini'
MOUNT = np.eye(4)
MOUNT[:3, 3] = [.315, 0., .087]
BASE = MOUNT.copy()
BASE[2, 3] += .32
EXTEND = [-.01, 0., 0., 0.]
STEP = [.0005, .01, .0028776988706882512, .0028776988706882512]
BODY_HIT = [-.02362415, .07502113, .16964146, .41836203]


def pose(box):
    result = np.eye(4)
    p = np.asarray(box['pose'])
    result[:3, 3] = p[:3]
    result[:3, :3] = Rotation.from_quat(p[[4, 5, 6, 3]]).as_matrix()
    return result


def test_body_and_floor_are_in_plate_coordinates():
    mount = MOUNT.copy()
    mount[:3, :3] = Rotation.from_euler('xyz', [.12, -.1, .5]).as_matrix()
    body = body_world(mount)['cuboid']
    for name, low, high in zip(BODY_NAMES, BODY_MIN, BODY_MAX, strict=True):
        box = body[name]
        frame = mount @ pose(box)
        np.testing.assert_allclose(frame[:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(frame[:3, 3], (low+high)/2, atol=1e-12)
        np.testing.assert_allclose(box['dims'], high-low)
    static = {'cuboid': {'desk': body[BODY_NAMES[0]]}}
    for height in (.30, .46):
        base = BASE.copy()
        base[:3, :3] = Rotation.from_euler('xyz', [.2, -.3, 1.7]).as_matrix()
        base[:3, 3] = [50., -21., height]
        world = floor_world(static, base)
        target = _world_with_target_sphere(world, [.2, 0, .1])
        slab = target['cuboid'][FLOOR]
        top = base @ pose(slab)
        np.testing.assert_allclose(top[:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(top @ [0., 0., slab['dims'][2]/2, 1.], [50., -21., 0., 1.], atol=1e-12)
        assert 'desk' in world['cuboid'] and 'sphere' not in world
    assert list(static['cuboid']) == ['desk']


def test_invalid_pose_and_reserved_names_refused():
    for bad in [None, BASE*np.nan, np.diag([1., -1., 1., 1.]), np.eye(3)]:
        with pytest.raises(ValueError):
            floor_world({}, bad)
        with pytest.raises(ValueError):
            body_world(bad)
    with pytest.raises(ValueError):
        floor_world({'mesh': {FLOOR: {}}}, BASE)


def test_real_attachment_and_moving_link_clearance():
    arm = ArmSelfCollision(MODEL, margin_m=0., joint_uncertainty=[0.]*4)
    def gap(name, q):
        transform = MOUNT @ arm.link_poses(q)[name]
        xyz = (arm.local[name] @ transform[:3, :3].T + transform[:3, 3])[:, None, :]
        return (np.linalg.norm(xyz-np.clip(xyz, BODY_MIN, BODY_MAX), axis=-1)
                - arm.radii[name][:, None]).min()

    assert gap('plate', EXTEND) < 0
    assert all(gap(name, EXTEND) > 0 for name in arm.names if name != 'plate')
    assert arm.configuration_free(BODY_HIT)
    assert gap('gripper_claw_left', BODY_HIT) < 0


@pytest.mark.parametrize('method', ['get_sphere_distance', 'get_sphere_collision',
                                    'get_swept_sphere_distance', 'get_swept_sphere_collision'])
def test_body_only_mask_and_independent_buffers(method):
    class Buffer:
        def update_buffer_shape(self, shape, *_):
            self.shape = shape

    class World:
        def query(self, spheres, buf, weight, **kwargs):
            assert buf is main
            return np.array([[[2., 3., 4.]]])

    setattr(World, method, World.query)
    class Checker(BodyQueries, World):
        pass

    main = Buffer()
    checker = Checker()
    checker.tensor_args = object()
    checker._moving = np.array([1., 0., 1.])
    def query(spheres, buf, weight, **kwargs):
        assert buf is not main and buf.shape == spheres.shape
        return weight*np.ones(spheres.shape[:-1])

    checker._body = NS(collision_types={}, **{method: query})
    result = getattr(checker, method)(np.zeros((1, 1, 3, 4)), main, 5., env_query_idx=None)
    np.testing.assert_array_equal(result, [[[7., 3., 9.]]])


def test_worker_updates_mounted_world_on_replay_and_home(monkeypatch, tmp_path):
    seen = []
    class Planner:
        bounds = [[-1., 1.]]*4

        def __init__(self, model, *, world, body_from_plate):
            assert world == {}
            np.testing.assert_allclose(body_from_plate, MOUNT)

        def set_base(self, base):
            seen.append(np.asarray(base)[2, 3])

        def plan_joint(self, start, goal):
            return NS(positions=[start, goal])

    monkeypatch.setattr('elesim_pilot.robot.arm.curobo.CuRoboPlanner', Planner)
    monkeypatch.setattr('elesim_pilot.arm_trajectory.validate_replay', lambda *args: {})
    monkeypatch.setattr('elesim_pilot.curobo_warmup.restore', lambda *_: None)
    world = tmp_path/'world.yaml'
    world.write_text('{}')
    requests = iter([dict(type='plan', digest=[hashlib.sha256(world.read_bytes()).hexdigest()], base=BASE, saved={}, start=EXTEND,
                          expected_bounds=Planner.bounds, target=[0., 0., 0.]),
                     dict(type='home', digest=[hashlib.sha256(world.read_bytes()).hexdigest()], base=MOUNT, start=EXTEND, goal=EXTEND),
                     dict(type='stop')])
    sent = []
    _curobo_worker_process(NS(recv=lambda: next(requests), send=sent.append),
                           str(MODEL), str(world), body_from_plate=MOUNT)
    assert [s['type'] for s in sent] == ['stage', 'stage', 'result', 'home']
    assert sent[2]['ok']
    assert seen == pytest.approx([.407, .087])


def test_cuda_go2_surface_clearance_in_tilted_frames():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the mounted planner')
    pytest.importorskip('curobo')
    from curobo.geom.sdf.world import CollisionQueryBuffer, WorldCollisionConfig
    from curobo.geom.sdf.world_mesh import WorldMeshCollision
    from curobo.geom.types import WorldConfig
    from curobo.types.base import TensorDeviceType

    tensor = TensorDeviceType()
    radius = .010
    gaps = np.array([-.005, .005, .014, .016])

    def compare(scene, frame, surface):
        checker = WorldMeshCollision(WorldCollisionConfig(
            tensor, WorldConfig.from_dict(scene), cache={'obb': 3}))
        centers = surface + (gaps + radius)[:, None] * [0., 0., 1.]
        plate = (centers - frame[:3, 3]) @ frame[:3, :3]
        rows = np.column_stack((plate, np.full(len(gaps), radius)))

        def query(padding, esdf=False):
            spheres = tensor.to_device(rows).reshape(1, 1, -1, 4)
            spheres[..., 3] += padding
            buffer = CollisionQueryBuffer.initialize_from_shape(spheres.shape, tensor, checker.collision_types)
            result = checker.get_sphere_distance(spheres, buffer, tensor.to_device([1.]),
                                                 tensor.to_device([0.]), compute_esdf=esdf)
            return result.flatten().cpu().numpy()

        # cuRobo v0.7.8 ESDF gives signed center distance, positive inside.
        np.testing.assert_allclose(-query(0., esdf=True) - radius, gaps, atol=1e-6, rtol=0.)
        for margin in (0., .015):
            np.testing.assert_array_equal(query(margin) > 0, gaps < margin)

    for height, roll, pitch, shift in ((.32, 0., 0., 0.), (.22, .20, -.15, .02), (.39, -.18, .22, -.02)):
        body = MOUNT.copy()
        body[:3, :3] = Rotation.from_euler('xyz', [shift, -2*shift, shift]).as_matrix()
        body[:3, 3] += [shift, -shift, shift]
        base = np.eye(4)
        base[:3, :3] = Rotation.from_euler('xyz', [roll, pitch, .4]).as_matrix()
        base[:3, 3] = [1.2, -.6, height]
        world = base @ body
        compare(floor_world({}, world), world, np.array([*world[:2, 3], 0.]))
        compare(body_world(body), body, np.array([0., 0., BODY_MAX[0, 2]]))


def test_cuda_mounted_world_detects_body_and_refreshes_floor():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the mounted planner')
    pytest.importorskip('curobo')
    planner = CuRoboPlanner(MODEL, world={}, body_from_plate=MOUNT)
    assert planner._plate_boxes is not None
    high = BASE.copy()
    high[2, 3] = 1.5
    planner.set_base(high)
    planner.validate_configuration(EXTEND)
    with pytest.raises(CuRoboError, match='world='):
        planner.validate_configuration([-.02413606, .19157067, .29308539, .43241396])
    with pytest.raises(CuRoboError, match='world='):
        planner.validate_configuration([-.1240848, .8998791, .31651764, .44376004])
    with pytest.raises(CuRoboError, match='floor'):
        planner.set_base(np.eye(4))
    floor_hit = [-.00648575, .13379299, .3295105, .02092143]
    planner.validate_configuration(floor_hit)
    planner.set_base(BASE)
    with pytest.raises(CuRoboError, match='world='):
        planner.validate_configuration(floor_hit)
    planner.validate_configuration(EXTEND)
    path = np.tile(EXTEND, (2001, 1))
    planner.validate_hug_path(path, start=EXTEND, max_step=STEP)
    path[-1] = floor_hit
    with pytest.raises(CuRoboError, match='world='):
        planner.validate_hug_path(path, start=EXTEND, max_step=STEP)
    if shutil.which("node"):
        from workbench.research.debug.mounted_hug_collision import commands
        path = commands(100)[1]
        planner.validate_hug_path(path, start=path[0] + [.0008, .04, .003, -.005], max_step=STEP)


def test_set_base_refreshes_static_world_and_target_restore(monkeypatch):
    import sys
    import threading
    class Config(dict):
        def get_collision_check_world(self):
            return self

    monkeypatch.setitem(sys.modules, 'curobo.geom.types', NS(WorldConfig=NS(from_dict=Config)))
    planner = CuRoboPlanner.__new__(CuRoboPlanner)
    planner._lock = threading.RLock()
    planner._static_world = {'cuboid': {'desk': body_world(MOUNT)['cuboid'][BODY_NAMES[0]]}}
    planner._mounted_checker = object()
    updated = []
    planner.motion = NS(update_world=updated.append)
    for z in [.407, .32]:
        frame = BASE.copy()
        frame[2, 3] = z
        with planner.at_base(frame):
            assert planner._world_config is updated[-1]
            assert 'desk' in planner.world['cuboid']
            assert _world_with_target_sphere(planner.world, [1, 0, 0])['cuboid'][FLOOR] == updated[-1]['cuboid'][FLOOR]
    assert len(updated) == 2
    assert updated[0]['cuboid'][FLOOR] != updated[1]['cuboid'][FLOOR]
    assert FLOOR not in planner._static_world['cuboid']


def test_cached_ik_uses_mount_and_latest_pose_for_validation(monkeypatch):
    from contextlib import contextmanager
    from elesim_pilot.robot.arm.iklib import solver

    events = []
    @contextmanager
    def at_base(frame):
        events.append(frame[2, 3])
        yield
        events.append('release')

    def load(model, world, mount):
        np.testing.assert_allclose(np.array(mount).reshape(4, 4), MOUNT)
        return NS(at_base=at_base, validate_configuration=lambda q: events.append(q))

    monkeypatch.setattr(solver, '_load_curobo', load)
    context = dict(curobo_paths=('model', 'world'), body_from_plate=MOUNT, base_world_T=BASE)
    solver.validate_backend_configuration(context, EXTEND)
    assert events == [BASE[2, 3], EXTEND, 'release']


def test_only_rail_contact_is_masked_in_plate_layer():
    class Buffer:
        def update_buffer_shape(self, *_):
            pass

    class World:
        def get_sphere_distance(self, *args):
            return np.array([[[1., 1.]]])

    class Checker(BodyQueries, World):
        pass

    checker = Checker()
    checker.tensor_args = object()
    checker._moving = np.array([0., 1.])
    checker._body = NS(collision_types={}, get_sphere_distance=lambda *_: np.array([[[2., 2.]]]))
    def plate_cost(points, buffer):
        assert (points[..., 0, :] == 0).all()
        assert (points[..., 1, :] == 1).all()
        return np.array([[[4., 4.]]])

    checker._plate = NS(collision_types={}, get_sphere_distance=plate_cost)
    result = checker.get_sphere_distance(np.ones((1, 1, 2, 4)), Buffer())
    np.testing.assert_array_equal(result, [[[3., 7.]]])


def test_plate_target_in_mount_frame():
    import json
    planner = CuRoboPlanner.__new__(CuRoboPlanner)
    planner._plate_boxes = np.array(json.loads((MODEL/'metadata.json').read_text())['mounted_collision']['plate_boxes_m'])
    with pytest.raises(CuRoboError, match='target'):
        planner._sphere_center_tensor([-.44, .01, .1])


def test_mounted_hug_samples_and_negative_controls():
    from workbench.research.debug.mounted_hug_collision import MountedGeometry, batch_contacts
    geometry = MountedGeometry()
    assert len(geometry.all_radii) == 866
    assert len(geometry.pair_radii) == 64
    qs = np.array([EXTEND, [0., -.59649104, -.26424032, -.59151935],
                   [-.02413606, .19157067, .29308539, .43241396],
                   [-.1240848, .8998791, .31651764, .44376004],
                   [-.00648575, .13379299, .3295105, .02092143]])
    assert not geometry.original.configuration_free(qs[1])
    np.testing.assert_array_equal(batch_contacts(geometry, qs), [False, False, True, True, True])
    for q, obstacle in zip(qs[2:], (3, 2, 4), strict=True):
        _, gaps = geometry.gaps(q)
        assert gaps[obstacle] < 0 and np.all(np.delete(gaps, obstacle) > 0)
    random_q = np.random.default_rng(41).uniform(*geometry.original.bounds.T, (48, 4))
    np.testing.assert_array_equal(batch_contacts(geometry, random_q),
                                  [min(geometry.gaps(q)[1]) <= 0 for q in random_q])


@pytest.mark.skipif(not shutil.which("node"), reason="Node solver unavailable")
def test_mounted_profile_checks_every_sample_of_servo_d100():
    from workbench.research.debug.mounted_hug_collision import MountedGeometry, batch_contacts, commands
    legacy = Path(__file__).parent / "fixtures/hug_underslung"
    point, path = commands(100, legacy)
    assert point == 179 and path.shape == (2001, 4)
    geometry = MountedGeometry(legacy)
    q = np.clip(path, *geometry.original.bounds.T)
    assert np.max(abs(path-q)) <= 1e-7
    assert not geometry.original.configuration_free(q[844])
    assert not batch_contacts(geometry, q).any()
    assert not batch_contacts(geometry.claw_envelope(0., .02), q).any()


def test_hug_envelopes_match_independent_link_local_stroke():
    from elesim_pilot.robot.arm.curobo import _place_hug_envelopes
    from workbench.research.debug.mounted_hug_collision import MountedGeometry

    geometry = MountedGeometry()
    poses = [geometry.original.link_poses(q) for q in (EXTEND, [-.09, .7, -.27, -.56])]
    names = ['housing', 'gripper_claw_left', 'gripper_claw_right']

    def clouds(model):
        return np.stack([np.concatenate([
            np.c_[model.local[n] @ pose[n][:3, :3].T + pose[n][:3, 3], model.radii[n]]
            for n in names]) for pose in poses])

    rows = np.repeat(clouds(geometry)[None], 8, axis=0)
    indices = np.arange(rows.shape[2])
    _place_hug_envelopes(rows, indices[-196:-98], indices[-98:], np.arange(8)[:, None, None, None])
    for i, row in enumerate(rows):
        reference = geometry.claw_envelope(.0025*i, .0025*(i+1))
        np.testing.assert_allclose(row, clouds(reference), atol=1e-9)


def test_hug_worker_checks_original_samples_without_planning(monkeypatch, tmp_path):
    calls = []
    path = np.tile(EXTEND, (2001, 1))
    path[511, 1] = .15

    class Planner:
        bounds = [[-1., 1.]]*4

        def __init__(self, model, *, world, body_from_plate):
            np.testing.assert_equal(body_from_plate, MOUNT)

        def set_base(self, frame):
            np.testing.assert_equal(frame, BASE)

        def validate_hug_path(self, positions, *, start, max_step):
            np.testing.assert_array_equal(start, measured)
            np.testing.assert_array_equal(max_step, STEP)
            np.testing.assert_array_equal(positions, path)
            calls.append(len(positions))
            if len(calls) == 2:
                raise CuRoboError('self collision')

    monkeypatch.setattr('elesim_pilot.robot.arm.curobo.CuRoboPlanner', Planner)
    monkeypatch.setattr('elesim_pilot.curobo_warmup.restore', lambda *_: None)
    world = tmp_path/'world.yaml'
    world.write_text('{}')
    measured = np.array(EXTEND) + [0., .04, 0., 0.]
    request = dict(type='validate_hug', digest=[hashlib.sha256(world.read_bytes()).hexdigest()], base=BASE, start=measured, max_step=STEP,
                   expected_bounds=Planner.bounds, positions=path)
    requests = iter([request, request, dict(type='stop')])
    sent = []
    _curobo_worker_process(NS(recv=lambda: next(requests), send=sent.append),
                           str(MODEL), str(world), body_from_plate=MOUNT)
    assert calls == [2001, 2001]
    assert [m for m in sent if m['type'] != 'stage'] == [
        {'type': 'validate_hug', 'ok': True},
        {'type': 'result', 'ok': False, 'error': 'self collision'}]


def test_hug_validator_requires_mounted_profile_and_timed_samples():
    planner = CuRoboPlanner.__new__(CuRoboPlanner)
    planner._mounted_checker = None
    with pytest.raises(CuRoboError, match='mounted'):
        planner.validate_hug_path(np.tile(EXTEND, (2001, 1)), start=EXTEND, max_step=STEP)
    planner._mounted_checker = object()
    planner._plate_boxes = object()
    with pytest.raises(CuRoboError, match='2001'):
        planner.validate_hug_path(np.tile(EXTEND, (2000, 1)), start=EXTEND, max_step=STEP)
    with pytest.raises(CuRoboError, match='nonfinite'):
        planner.validate_hug_path(np.full((2001, 4), np.nan), start=EXTEND, max_step=STEP)


def test_hug_entry_grid_covers_independent_axes_and_stays_bounded():
    from elesim_pilot.robot.arm.curobo import hug_entry_samples

    goal = np.asarray(EXTEND)
    assert hug_entry_samples(goal, goal, STEP).shape == (0, 4)
    measured = goal + [.0008, -.04, .003, -.005]
    grid = np.vstack((hug_entry_samples(measured, goal, STEP), goal))
    np.testing.assert_array_equal(grid[0], measured)
    axes = [np.unique(axis) for axis in grid.T]
    assert len(grid) == np.prod([len(axis) for axis in axes])
    for axis, limit in zip(axes, STEP, strict=True):
        assert np.max(np.diff(axis)) <= limit + 1e-12
    assert np.any(np.all(grid == [measured[0], 0., measured[2], 0.], axis=1))
    with pytest.raises(CuRoboError, match='budget'):
        hug_entry_samples(measured, goal, [1e-8]*4)
    with pytest.raises(CuRoboError, match='step'):
        hug_entry_samples(measured, goal, [0.]*4)


def test_hug_collision_only_on_entry_rejects_unchanged_timed_path():
    planner = CuRoboPlanner.__new__(CuRoboPlanner)
    planner._mounted_checker = planner._plate_boxes = object()
    indices = NS(numel=lambda: 98)
    kin = NS(get_sphere_index_from_link_name=lambda _: indices)
    planner.motion = NS(kinematics=NS(kinematics_config=kin))
    planner._ordered_path = lambda points: points
    path = np.tile(EXTEND, (2001, 1))
    original = path.copy()
    start = path[0] + [0., .02, 0., 0.]

    def validate(points, target, *, claws):
        np.testing.assert_array_equal(points[-2001:], original)
        np.testing.assert_array_equal(points[0], start)
        assert target is None and len(claws) == 2
        if np.any(np.isclose(points[:, 1], .01)):
            raise CuRoboError("entry midpoint collision")

    planner._validate_device_collisions = validate
    with pytest.raises(CuRoboError, match="entry midpoint collision"):
        planner.validate_hug_path(path, start=start, max_step=STEP)
    np.testing.assert_array_equal(path, original)


def test_cached_ik_reloads_same_path_when_world_changes(monkeypatch, tmp_path):
    from elesim_pilot.robot.arm.iklib import solver

    world = tmp_path/'world.yaml'
    world.write_text('{}')
    monkeypatch.setattr('elesim_pilot.robot.arm.curobo.CuRoboPlanner',
                        lambda model, **kw: NS(**kw))
    mount = tuple(MOUNT.flat)
    original = solver._load_curobo(str(tmp_path), world, mount)
    assert solver._load_curobo(str(tmp_path), world, mount) is original
    world.write_text('cuboid: {desk: {dims: [1,1,1], pose: [0,0,0,1,0,0,0]}}')
    current = solver._load_curobo(str(tmp_path), world, mount)
    assert current is not original and 'desk' in current.world['cuboid']
    world.unlink()
    with pytest.raises(FileNotFoundError):
        solver._load_curobo(str(tmp_path), world, mount)
