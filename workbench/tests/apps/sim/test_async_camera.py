from __future__ import annotations

import multiprocessing as mp
import os
import pickle
from pathlib import Path
import queue
import threading
import time

import numpy as np
import pytest

from elesim_sim.runtime import SimScene
from elesim_sim.vision.sim_camera.async_worker import (
    CameraRenderSpec,
    CameraStateSnapshot,
    CameraRenderWorker,
    SharedRgbdMailbox,
    _CameraSnapshotCache,
    _FixedReplicaPose,
    _apply_snapshot,
    _camera_render_process_main,
    _genesis_init_kwargs,
    _make_urdf_morph,
    _put_latest_frame_result,
    movable_urdf_joint_names,
    resolve_single_dof_indices,
)
from elesim_sim.vision.sim_camera.mount import (
    Node9EyeInHandCamera,
    ObserverCamera,
    ObserverViewState,
)
from elesim_sim.vision.sim_camera.types import SimCameraIntrinsics


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
MODEL_ROOT = REPO_ROOT / "payload" / "data" / "models" / "assemblies" / "zed-mini"
CONFIG_ROOT = REPO_ROOT / "payload" / "config" / "sim"
CALIBRATION_ROOT = REPO_ROOT / "payload" / "data" / "calibration" / "cameras"


@pytest.mark.parametrize("outcome", ["cancelled", "cancel_on_release", "device_error", "build_error"])
def test_camera_preloads_before_physics_but_waits_to_build(monkeypatch, outcome):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    events = []
    ready, stop = threading.Event(), threading.Event()
    results = queue.Queue()

    def wait(timeout):
        assert not ready.is_set() and results.empty()
        events.append("wait")
        if outcome in ("cancelled", "cancel_on_release"):
            stop.set()
        return outcome != "cancelled"

    def init(**kwargs):
        events.append("init")
        if outcome == "device_error":
            raise RuntimeError("device failed")

    def build():
        events.append("build")
        raise RuntimeError("build failed")

    scene = Mock()
    scene.add_entity.side_effect = lambda morph: events.append("robot") or Mock()
    scene.build.side_effect = build
    scene.destroy.side_effect = lambda: events.append("scene destroyed")
    genesis = Mock()
    genesis.init.side_effect = init
    genesis.Scene.return_value = scene
    genesis.destroy.side_effect = lambda: events.append("destroy")
    monkeypatch.setitem(sys.modules, "genesis", genesis)
    monkeypatch.setattr(ObserverCamera, "create", lambda *a, **kw: events.append("camera"))
    spec = CameraRenderSpec(
        urdf_path="visual.urdf", robot_pos=(0., 0., 0.), robot_euler_deg=(0., 0., 0.),
        use_gpu=True, gpu_convert=False, dt=.01, gravity=(0., 0., 0.), substeps=1, floor=False,
    )
    _camera_render_process_main(
        spec, ("observer",), {}, queue.Queue(), results, {}, ready, stop, SimpleNamespace(wait=wait),
    )
    assert ready.is_set()
    if outcome == "device_error":
        assert events == ["init", "destroy"]
        assert results.get_nowait() == {"type": "ready", "ok": False, "error": "device failed"}
    else:
        expected = ["init", "robot", "camera", "wait"]
        if outcome == "build_error":
            expected.append("build")
            assert results.get_nowait() == {"type": "ready", "ok": False, "error": "build failed"}
        else:
            assert results.empty()
        assert events == expected + ["scene destroyed", "destroy"]


def test_shared_rgbd_mailbox_is_latest_only_and_coherent() -> None:
    mailbox = SharedRgbdMailbox.create(mp.get_context("fork"), width=4, height=3)
    first_color = np.full((3, 4, 3), 7, dtype=np.uint8)
    first_depth = np.full((3, 4), 700, dtype=np.uint16)
    second_color = np.full((3, 4, 3), 9, dtype=np.uint8)
    second_depth = np.full((3, 4), 900, dtype=np.uint16)

    assert mailbox.publish(first_color, first_depth, captured_at=1.0) == 1
    assert mailbox.publish(second_color, second_depth, captured_at=2.0) == 2

    color, depth, sequence, captured_at = mailbox.latest()
    assert sequence == 2
    assert captured_at == 2.0
    np.testing.assert_array_equal(color, second_color)
    np.testing.assert_array_equal(depth, second_depth)


def test_frame_result_queue_replaces_stale_metadata_per_stream() -> None:
    results: queue.Queue[dict[str, object]] = queue.Queue(maxsize=1)
    assert _put_latest_frame_result(
        results, {"type": "frame", "stream": "observer", "sequence": 1}
    )
    assert _put_latest_frame_result(
        results, {"type": "frame", "stream": "observer", "sequence": 2}
    )

    assert results.get_nowait()["sequence"] == 2


def test_render_snapshot_is_serializable_and_has_epoch_fields() -> None:
    snapshot = CameraStateSnapshot(
        epoch=3,
        sim_step=12,
        sim_time_s=0.24,
        arm_q=(1.0, 2.0, 3.0, 4.0),
        robot_joint_positions=(0.0, 1.0),
        observer_pos=(1.0, 2.0, 3.0),
        observer_lookat=(0.0, 0.0, 0.0),
        target_position=(0.5, 0.0, 0.2),
    )
    restored = pickle.loads(mp.reduction.ForkingPickler.dumps(snapshot))
    assert restored == snapshot
    assert restored.epoch == 3
    assert snapshot.sim_step == 12
    assert snapshot.robot_joint_positions == (0.0, 1.0)
    assert snapshot.target_position == (0.5, 0.0, 0.2)


def test_rgbd_snapshot_uses_measured_geometry_and_encoder_values() -> None:
    from types import SimpleNamespace as NS
    from elesim_protocol import SimQ
    class Entity:
        def get_joint(self, name):
            return NS(dofs_idx_local={'arm_a': 0, 'arm_b': 1}[name])
        def get_dofs_position(self, *, dofs_idx_local):
            return np.array([.2, -.3])[dofs_idx_local]
        def get_pos(self):return np.array([.1, .2, .32])
        def get_quat(self):return np.array([1., 0., 0., 0.])
    entity=Entity()
    mover=NS(entity=entity,camera_joint_position_map=lambda:{'arm_a':.9,'arm_b':.9},
        measured_4dof_q=lambda:SimQ(-.12,0.,-.3,.3))
    stale=NS(camera_render_state=lambda:({},(0.,0.,0.),(1.,0.,0.,0.)))
    scene=SimScene(mover=mover,go2_entity=entity,go2=stale,
        camera_joint_names=('arm_a','arm_b'),camera_hand_eye_joint_names=('arm_a','arm_b'))
    snapshot=scene._camera_state_snapshot(arm_q=(0.,0.,0.,0.),sim_time_s=1.)
    assert snapshot.robot_joint_positions==(.2,-.3)
    assert snapshot.hand_eye_robot_joint_positions==(.2,-.3)
    assert snapshot.root_pos==(.1,.2,.32)
    assert snapshot.arm_q==(-.12,0.,-.3,.3)
    assert snapshot.capture_time_s>0


def test_render_replica_applies_observer_pose_snapshot() -> None:
    class Camera:
        def __init__(self) -> None:
            self.poses = []

        def set_pose(self, *, pos, lookat, up):
            self.poses.append((tuple(pos), tuple(lookat), tuple(up)))

    camera = Camera()
    observer = ObserverCamera(
        camera=camera,
        intrinsics=SimCameraIntrinsics(100.0, 100.0, 32.0, 24.0, 64, 48),
        pos=(0.0, -2.0, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )
    changed = _apply_snapshot(
        entity=object(),
        robot_dof_indices=(),
        mock_entities={},
        target_entity=None,
        observer=observer,
        snapshot=CameraStateSnapshot(
            epoch=0,
            sim_step=1,
            sim_time_s=0.02,
            observer_pos=(1.0, -2.0, 1.0),
            observer_lookat=(1.0, 0.0, 0.0),
        ),
    )

    assert changed is True
    assert observer.pos == (1.0, -2.0, 1.0)
    assert observer.lookat == (1.0, 0.0, 0.0)
    assert camera.poses[-1] == (
        (1.0, -2.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def test_observer_pose_failure_is_not_silenced() -> None:
    class Camera:
        def set_pose(self, **_kwargs) -> None:
            raise RuntimeError("observer pose failed")

    observer = ObserverCamera(
        camera=Camera(),
        intrinsics=SimCameraIntrinsics(100.0, 100.0, 32.0, 24.0, 64, 48),
        pos=(0.0, -2.0, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )

    with pytest.raises(RuntimeError, match="observer pose failed"):
        observer._apply_pose()


def test_render_replica_maps_floating_source_joints_by_name() -> None:
    """A fixed visual replica must not reuse floating-source DOF offsets."""

    class Joint:
        def __init__(self, index: int) -> None:
            self.dofs_idx_local = index

    class Entity:
        # The source's floating base would put these joints at (7, 9), while
        # this fixed visual replica has a compact, independently built layout.
        joints = {"arm_shoulder": Joint(2), "arm_elbow": Joint(5)}

        def __init__(self) -> None:
            self.position_writes = []

        def get_joint(self, name: str) -> Joint:
            return self.joints[name]

        def set_dofs_position(self, values, *, dofs_idx_local) -> None:
            self.position_writes.append(
                (tuple(float(value) for value in values), tuple(dofs_idx_local))
            )

    entity = Entity()
    # The source/floating-base positions would be at (7, 9). Resolve the
    # independently built fixed replica by names instead of reusing them.
    visual_dof_indices = resolve_single_dof_indices(
        entity, ("arm_shoulder", "arm_elbow")
    )
    changed = _apply_snapshot(
        entity=entity,
        robot_dof_indices=visual_dof_indices,
        mock_entities={},
        target_entity=None,
        observer=None,
        snapshot=CameraStateSnapshot(
            epoch=0,
            sim_step=1,
            sim_time_s=0.02,
            robot_joint_positions=(0.25, -0.5),
        ),
    )

    assert changed is False
    assert entity.position_writes == [((0.25, -0.5), (2, 5))]


def test_render_replica_fails_visibly_for_an_unmapped_source_joint() -> None:
    class Joint:
        dofs_idx_local = 1

    class Entity:
        def get_joint(self, name: str) -> Joint:
            if name == "arm_shoulder":
                return Joint()
            raise KeyError(name)

        def set_dofs_position(self, *_args, **_kwargs) -> None:
            raise AssertionError("an incomplete joint map must not be applied")

    with pytest.raises(KeyError, match="arm_elbow"):
        resolve_single_dof_indices(Entity(), ("arm_shoulder", "arm_elbow"))


def test_render_replica_rejects_a_joint_position_count_mismatch() -> None:
    class Entity:
        def set_dofs_position(self, *_args, **_kwargs) -> None:
            raise AssertionError("a mismatched snapshot must not be applied")

    with pytest.raises(RuntimeError, match="size mismatch"):
        _apply_snapshot(
            entity=Entity(),
            robot_dof_indices=(2, 5),
            mock_entities={},
            target_entity=None,
            observer=None,
            snapshot=CameraStateSnapshot(
                epoch=0,
                sim_step=1,
                sim_time_s=0.02,
                robot_joint_positions=(0.25,),
            ),
        )


class _SnapshotEntity:
    def __init__(self, *, fail=None) -> None:
        self.calls = []
        self.fail = fail

    def _write(self, method, values, kwargs):
        self.calls.append((method, tuple(float(v) for v in values), kwargs))
        if self.fail == method:
            raise RuntimeError("snapshot write failed")

    def set_dofs_position(self, values, **kwargs):
        self._write("joints", values, kwargs)

    def set_pos(self, values, **kwargs):
        self._write("pos", values, kwargs)

    def set_quat(self, values, **kwargs):
        self._write("quat", values, kwargs)

    def zero_all_dofs_velocity(self):
        self.calls.append(("zero", (), {}))


def _snapshot_apply(entity, snapshot, *, cache=None, mocks=None, target=None, observer=None):
    return _apply_snapshot(
        entity, (2, 5), mocks or {}, target, observer, snapshot, cache=cache
    )


def _snapshot_full(*, epoch=0, step=1, **changes):
    values = dict(
        epoch=epoch, sim_step=step, sim_time_s=step * .01,
        robot_joint_positions=(.25, -.5),
        root_pos=(.3, -.2, .6), root_quat_wxyz=(1., 0., 0., 0.),
    )
    values.update(changes)
    return CameraStateSnapshot(**values)


def test_snapshot_defers_root_fk_and_flushes_with_one_joint_write():
    entity = _SnapshotEntity()
    _snapshot_apply(entity, _snapshot_full())
    assert entity.calls == [
        ("pos", (.3, -.2, .6), {"zero_velocity": False, "skip_forward": True}),
        ("quat", (1., 0., 0., 0.), {"zero_velocity": False, "skip_forward": True}),
        ("joints", (.25, -.5), {"dofs_idx_local": [2, 5]}),
    ]


@pytest.mark.parametrize("case", ["offset", "floating", "order", "joint", "collision", "subscriber"])
def test_fixed_replica_requires_unambiguous_visual_coordinates(case):
    from types import SimpleNamespace as NS

    gs = NS(use_zerocopy=True, device=NS(type="cpu"))
    solver = NS(n_envs=0, _subscribers=[1] if case == "subscriber" else [], _use_hibernation=False,
                _enable_collision=case == "collision", _disable_constraint=True,
                _links_offset_pos_is_identity=[case != "offset"], _links_offset_quat_is_identity=[True])
    joints = [NS(n_dofs=1, n_qs=1, qs_idx_local=[i], dofs_idx_local=[i]) for i in range(2)]
    if case == "joint":
        joints[0].qs_idx_local = [1]
    entity = NS(_solver=solver, base_link_idx=0, _is_attached=False, n_dofs=2, n_qs=2,
                base_link=NS(is_fixed=case != "floating"), joints=joints)
    assert _FixedReplicaPose.bind(gs, entity, (1, 0) if case == "order" else (0, 1)) is None


def test_fixed_replica_combines_root_and_joints_and_rejects_stale_views():
    from types import SimpleNamespace

    entity = _SnapshotEntity()
    entity._solver = SimpleNamespace(dyn_state=object(), _subscribers=[])
    entity.set_qpos = lambda q, **kwargs: entity._write("full", q, kwargs)
    plan = _FixedReplicaPose(entity, entity._solver.dyn_state, np.zeros(3), np.zeros(4))
    cache = _CameraSnapshotCache(fixed_pose=plan)

    def apply(snapshot):
        _apply_snapshot(entity, (0, 1), {}, None, None, snapshot, cache=cache)

    apply(_snapshot_full())
    apply(_snapshot_full(step=2))
    assert entity.calls == [("full", (.25, -.5), {"zero_velocity": True})]
    np.testing.assert_equal(plan.position, [.3, -.2, .6])
    np.testing.assert_equal(plan.quaternion, [1., 0., 0., 0.])
    apply(_snapshot_full(root_pos=(1., 2., 3.), robot_joint_positions=None))
    assert entity.calls[-1] == ("pos", (1., 2., 3.), {})
    entity._solver.dyn_state = object()
    apply(_snapshot_full(epoch=1, root_pos=(4., 5., 6.)))
    assert [item[0] for item in entity.calls[-3:]] == ["pos", "quat", "joints"]
    np.testing.assert_equal(plan.position, [.3, -.2, .6])


def test_snapshot_cache_skips_exact_unchanged_state_and_invalidates_epoch():
    entity, cache = _SnapshotEntity(), _CameraSnapshotCache()
    _snapshot_apply(entity, _snapshot_full(), cache=cache)
    assert len(entity.calls) == 3
    _snapshot_apply(entity, _snapshot_full(step=2), cache=cache)
    assert len(entity.calls) == 3
    _snapshot_apply(entity, _snapshot_full(epoch=1, step=3), cache=cache)
    assert len(entity.calls) == 6


def test_snapshot_changed_root_flushes_even_when_joint_values_are_identical():
    entity, cache = _SnapshotEntity(), _CameraSnapshotCache()
    _snapshot_apply(entity, _snapshot_full(), cache=cache)
    entity.calls.clear()
    _snapshot_apply(entity, _snapshot_full(step=2, root_pos=(.4, -.2, .6)), cache=cache)
    assert entity.calls == [
        ("pos", (.4, -.2, .6), {"zero_velocity": False, "skip_forward": True}),
        ("joints", (.25, -.5), {"dofs_idx_local": [2, 5]}),
    ]


def test_snapshot_partial_root_keeps_immediate_fk_and_omitted_fields():
    entity, cache = _SnapshotEntity(), _CameraSnapshotCache()
    _snapshot_apply(entity, _snapshot_full(), cache=cache)
    entity.calls.clear()
    partial = _snapshot_full(step=2, robot_joint_positions=None, root_pos=(.4, -.2, .6),
                             root_quat_wxyz=None)
    _snapshot_apply(entity, partial, cache=cache)
    assert entity.calls == [("pos", (.4, -.2, .6), {})]
    _snapshot_apply(entity, _snapshot_full(step=3, root_pos=(.4, -.2, .6)), cache=cache)
    assert entity.calls == [("pos", (.4, -.2, .6), {})]


def test_snapshot_cache_applies_joint_override_and_only_changed_values():
    entity, cache = _SnapshotEntity(), _CameraSnapshotCache()
    _apply_snapshot(entity, (2, 5), {}, None, None, _snapshot_full(),
                    joint_positions=(.75, .1), cache=cache)
    entity.calls.clear()
    _apply_snapshot(entity, (2, 5), {}, None, None, _snapshot_full(step=2),
                    joint_positions=(.75, .2), cache=cache)
    assert entity.calls == [("joints", (.75, .2), {"dofs_idx_local": [2, 5]})]


def test_snapshot_cache_retries_failed_snapshot_without_committing_any_values():
    entity, cache = _SnapshotEntity(fail="joints"), _CameraSnapshotCache()
    with pytest.raises(RuntimeError, match="snapshot write failed"):
        _snapshot_apply(entity, _snapshot_full(), cache=cache)
    entity.fail = None
    entity.calls.clear()
    _snapshot_apply(entity, _snapshot_full(), cache=cache)
    assert [call[0] for call in entity.calls] == ["pos", "quat", "joints"]


def test_snapshot_cache_preserves_mock_activation_and_omitted_orientation():
    entity, cache = _SnapshotEntity(), _CameraSnapshotCache()
    first, second = _SnapshotEntity(), _SnapshotEntity()
    mocks = {"first": first, "second": second}
    snapshot = _snapshot_full(mock_asset_id="first", mock_position=(1., 2., 3.),
                              mock_euler_deg=(0., 0., 90.))
    _snapshot_apply(entity, snapshot, cache=cache, mocks=mocks)
    assert [call[0] for call in first.calls] == ["pos", "quat"]
    assert second.calls == [("pos", (0., 0., -100.), {})]
    first.calls.clear()
    second.calls.clear()
    _snapshot_apply(entity, snapshot, cache=cache, mocks=mocks)
    assert first.calls == second.calls == []
    switched = _snapshot_full(step=2, mock_asset_id="second", mock_position=(4., 5., 6.))
    _snapshot_apply(entity, switched, cache=cache, mocks=mocks)
    assert first.calls == [("pos", (0., 0., -100.), {})]
    assert second.calls == [("pos", (4., 5., 6.), {})]
    first.calls.clear()
    _snapshot_apply(entity, snapshot, cache=cache, mocks=mocks)
    assert first.calls == [("pos", (1., 2., 3.), {})]


def test_snapshot_cache_skips_static_target_but_applies_movement_and_reset():
    entity, target, cache = _SnapshotEntity(), _SnapshotEntity(), _CameraSnapshotCache()
    snapshot = _snapshot_full(target_position=(.8, 0., .2))
    _snapshot_apply(entity, snapshot, cache=cache, target=target)
    _snapshot_apply(entity, snapshot, cache=cache, target=target)
    assert target.calls == [("pos", (.8, 0., .2), {}), ("zero", (), {})]
    _snapshot_apply(entity, _snapshot_full(step=3, target_position=(.9, 0., .2)),
                    cache=cache, target=target)
    _snapshot_apply(entity, _snapshot_full(epoch=1, target_position=(.9, 0., .2)),
                    cache=cache, target=target)
    assert target.calls[2:] == [("pos", (.9, 0., .2), {}), ("zero", (), {})] * 2


def test_snapshot_cache_applies_observer_once_and_preserves_partial_pose():
    class Camera:
        def __init__(self):
            self.poses = []

        def set_pose(self, **kwargs):
            self.poses.append(kwargs)

    camera, cache = Camera(), _CameraSnapshotCache()
    observer = ObserverCamera(
        camera=camera, intrinsics=SimCameraIntrinsics(100., 100., 32., 24., 64, 48),
        pos=(0., -2., 1.), lookat=(0., 0., 0.),
    )
    entity = _SnapshotEntity()
    original = _snapshot_full(observer_pos=observer.pos, observer_lookat=observer.lookat)
    assert not _snapshot_apply(entity, original, cache=cache, observer=observer)
    assert not _snapshot_apply(entity, original, cache=cache, observer=observer)
    assert len(camera.poses) == 1
    moved = _snapshot_full(step=2, observer_pos=(1., -2., 1.))
    assert _snapshot_apply(entity, moved, cache=cache, observer=observer)
    assert observer.lookat == (0., 0., 0.)
    assert len(camera.poses) == 2


def test_observer_capture_forces_refresh_after_robot_state_snapshot() -> None:
    """Robot motion must force a fresh observer render even at a fixed pose."""

    class Camera:
        def __init__(self) -> None:
            self.render_calls = []

        def set_pose(self, **_kwargs) -> None:
            return None

        def render(self, **kwargs):
            self.render_calls.append(kwargs)
            return np.ones((2, 2, 3), dtype=np.float32), None, None, None

    class Entity:
        def __init__(self) -> None:
            self.position_writes = []

        def set_dofs_position(self, values, *, dofs_idx_local) -> None:
            self.position_writes.append(
                (tuple(float(value) for value in values), tuple(dofs_idx_local))
            )

    camera = Camera()
    observer = ObserverCamera(
        camera=camera,
        intrinsics=SimCameraIntrinsics(100.0, 100.0, 1.0, 1.0, 2, 2),
        pos=(3.5, 0.5, 2.5),
        lookat=(0.0, 0.0, 0.5),
    )
    entity = Entity()
    for step, position in ((1, 0.1), (2, 0.7)):
        _apply_snapshot(
            entity=entity,
            robot_dof_indices=(0,),
            mock_entities={},
            target_entity=None,
            observer=observer,
            snapshot=CameraStateSnapshot(
                epoch=0,
                sim_step=step,
                sim_time_s=0.02 * step,
                robot_joint_positions=(position,),
                observer_pos=observer.pos,
                observer_lookat=observer.lookat,
            ),
        )
        observer.capture(
            rgb_enabled=True,
            depth_enabled=False,
            prefer_gpu=False,
            force_render=True,
        )

    assert entity.position_writes == [((0.1,), (0,)), ((0.7,), (0,))]
    assert [call["force_render"] for call in camera.render_calls] == [True, True]


def test_hand_eye_capture_propagates_force_render() -> None:
    class Camera:
        def __init__(self) -> None:
            self.render_calls = []
            self.events = []

        def move_to_attach(self) -> None:
            self.events.append("move")

        def render(self, **kwargs):
            self.events.append("render")
            self.render_calls.append(kwargs)
            return np.ones((2, 2, 3), dtype=np.float32), None, None, None

    camera = Camera()
    eye = Node9EyeInHandCamera(
        camera=camera,
        intrinsics=SimCameraIntrinsics(100.0, 100.0, 1.0, 1.0, 2, 2),
    )
    eye.capture(
        rgb_enabled=True,
        depth_enabled=False,
        prefer_gpu=False,
        force_render=True,
    )

    assert camera.events[:2] == ["move", "render"]
    assert camera.render_calls == [
        {"rgb": True, "depth": False, "force_render": True}
    ]


def test_visual_worker_keeps_fk_off_physics_gpu() -> None:
    fake_genesis = type("Genesis", (), {"gpu": object(), "cpu": object()})()

    kwargs = _genesis_init_kwargs(fake_genesis, use_gpu=True)

    assert kwargs == {"backend": fake_genesis.cpu, "logging_level": "warning"}


def test_visual_morph_merges_fixed_links_without_deprecated_ik_option() -> None:
    captured = {}

    class Morphs:
        @staticmethod
        def URDF(**kwargs):
            captured.update(kwargs)
            return object()

    fake_genesis = type("Genesis", (), {"morphs": Morphs()})()
    _make_urdf_morph(
        fake_genesis,
        "/model/visual.urdf",
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        fixed=True,
    )

    assert captured["merge_fixed_links"] is True
    assert "requires_jac_and_IK" not in captured


def test_render_spec_rejects_missing_urdf() -> None:
    with pytest.raises(ValueError, match="URDF"):
        CameraRenderSpec(
            urdf_path="",
            robot_pos=(0.0, 0.0, 0.0),
            robot_euler_deg=(0.0, 0.0, 0.0),
            use_gpu=False,
            gpu_convert=False,
            dt=0.02,
            gravity=(0.0, 0.0, -9.81),
            substeps=1,
            floor=True,
        )


def test_hand_eye_worker_uses_the_arm_visual_tree() -> None:
    root = MODEL_ROOT
    arm_urdf = root / "arm.urdf"
    robot_urdf = root / "robot.urdf"
    spec = CameraRenderSpec(
        urdf_path=str(robot_urdf),
        robot_pos=(0.0, 0.0, 0.4),
        robot_euler_deg=(0.0, 0.0, 0.0),
        use_gpu=False,
        gpu_convert=False,
        dt=0.02,
        gravity=(0.0, 0.0, -9.81),
        substeps=1,
        floor=False,
        hand_eye_config=str(
            CALIBRATION_ROOT / "zed_mini.hand_eye.json"
        ),
        hand_eye_urdf_path=str(arm_urdf),
        hand_eye_robot_pos=(0.35, 0.0, 0.48),
        hand_eye_robot_euler_deg=(0.0, 0.0, 0.0),
        hand_eye_robot_joint_names=movable_urdf_joint_names(str(arm_urdf)),
        robot_joint_names=movable_urdf_joint_names(str(robot_urdf)),
    )
    worker = CameraRenderWorker(
        spec,
        {"hand_eye_preview": (8, 6), "observer": (8, 6)},
        lambda _stream, _frame: None,
    )
    try:
        assert worker._spec_for_stream("observer").urdf_path == str(robot_urdf)
        hand_eye_spec = worker._spec_for_stream("hand_eye_preview")
        assert hand_eye_spec.urdf_path == str(arm_urdf)
        assert hand_eye_spec.robot_pos == (0.35, 0.0, 0.48)
        assert hand_eye_spec.robot_joint_names == movable_urdf_joint_names(str(arm_urdf))
    finally:
        worker.close()


def _observer_spec():
    return CameraRenderSpec(
        urdf_path="visual.urdf",
        robot_pos=(0.0, 0.0, 0.0),
        robot_euler_deg=(0.0, 0.0, 0.0),
        use_gpu=False,
        gpu_convert=False,
        dt=0.02,
        gravity=(0.0, 0.0, -9.81),
        substeps=1,
        floor=False,
    )


@pytest.mark.parametrize("gpu,count,system,threads,mode", [
    (True, 2, "microsoft-standard-WSL2", "1", "forkserver"),
    (True, 1, "microsoft-standard-WSL2", "1", "spawn"),
    (False, 2, "microsoft-standard-WSL2", "1", "spawn"),
    (True, 2, "linux", "1", "spawn"),
    (True, 2, "microsoft-standard-WSL2", "4", "spawn"),
])
def test_camera_context_is_local_to_wsl_dual_rendering(monkeypatch, gpu, count, system, threads, mode):
    from dataclasses import replace
    from elesim_sim.vision.sim_camera import async_worker

    preload = []
    monkeypatch.setattr(async_worker.platform, "release", lambda: system)
    monkeypatch.setattr(mp, "set_forkserver_preload", preload.extend)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", threads)
    monkeypatch.setattr(CameraRenderWorker, "start", lambda self, **kw: None)
    streams = dict.fromkeys(("observer", "hand_eye_preview")[:count], (8, 6))
    worker = CameraRenderWorker.start_for_scene(
        replace(_observer_spec(), use_gpu=gpu), streams, lambda *a: None,
        defer_build=True, wait=False, timeout_s=30,
    )
    try:
        assert worker._context.get_start_method() == mode
        assert preload == (["elesim_sim.vision.sim_camera._camera_preload"] if mode == "forkserver" else [])
    finally:
        worker.close()


def test_early_camera_imports_use_prepared_cache_and_defer_failures(monkeypatch):
    from multiprocessing import forkserver
    from types import SimpleNamespace
    from elesim_sim import cache
    from elesim_sim.vision.sim_camera import async_worker

    calls = []
    cfg = SimpleNamespace(camera_execution="async_process", sim_camera_enable=True,
                          sim_observer_camera_enable=True, hand_eye_config="eye", use_gpu=True)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("GALLIUM_DRIVER", "d3d12")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "glx")
    monkeypatch.setattr(async_worker.platform, "release", lambda: "microsoft-standard-WSL2")
    monkeypatch.setattr(cache, "prepare_runtime_cache", lambda: calls.append("cache"))
    monkeypatch.setattr(mp, "set_forkserver_preload", calls.extend)

    def unavailable():
        calls.append("start")
        raise OSError("unavailable")

    monkeypatch.setattr(forkserver, "ensure_running", unavailable)
    for arg in ("--cpu", "--no-sim-camera"):
        async_worker.start_camera_imports(cfg, [arg])
    cfg.sim_observer_camera_enable = False
    async_worker.start_camera_imports(cfg, [])
    assert not calls
    cfg.sim_observer_camera_enable = True
    async_worker.start_camera_imports(cfg, [])
    assert calls == ["cache", "elesim_sim.vision.sim_camera._camera_preload", "start"]


@pytest.mark.parametrize("driver,gl,share", [
    ("d3d12", "glx", True),
    ("d3d12", "egl", False),
    ("other", "glx", False),
])
def test_camera_preload_keeps_notification_queues_private(monkeypatch, driver, gl, share):
    import gc
    import runpy
    import sys
    from types import SimpleNamespace
    from elesim_sim.vision.sim_camera import async_worker

    parent = object()
    app = SimpleNamespace(windows=[], platform_event_loop=parent, PlatformEventLoop=object)
    pyglet = SimpleNamespace(app=app, gl=SimpleNamespace(current_context=None))
    monkeypatch.setenv("GALLIUM_DRIVER", driver)
    monkeypatch.setenv("PYOPENGL_PLATFORM", gl)
    monkeypatch.setitem(sys.modules, "pyglet", pyglet)
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(device=None))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    monkeypatch.setattr(gc, "freeze", lambda: None)
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda path: ["1"] if path == "/proc/self/task" else listdir(path))
    path = Path(async_worker.__file__).with_name("_camera_preload.py")
    prepare = runpy.run_path(str(path))["prepare_child"]
    assert app.platform_event_loop is parent
    prepare()
    first = app.platform_event_loop
    prepare()
    if share:
        assert first is not parent and app.platform_event_loop is not first
        pyglet.gl.current_context = object()
        with pytest.raises(RuntimeError, match="initialized renderer"):
            runpy.run_path(str(path))
    else:
        assert first is app.platform_event_loop is parent


@pytest.mark.parametrize("cause", [EOFError(), RuntimeError("render failed")])
def test_camera_preload_retries_only_startup_ipc_failure(monkeypatch, cause):
    from dataclasses import replace
    from elesim_sim.vision.sim_camera import async_worker

    modes = []
    monkeypatch.setattr(async_worker.platform, "release", lambda: "microsoft-standard-WSL2")
    monkeypatch.setattr(mp, "set_forkserver_preload", lambda names: None)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")

    def start(worker, **kw):
        modes.append(worker._context.get_start_method())
        assert kw == {"timeout_s": 30, "wait": False}
        worker.close()
        if len(modes) == 1:
            raise RuntimeError("startup") from cause

    monkeypatch.setattr(CameraRenderWorker, "start", start)

    def attempt():
        CameraRenderWorker.start_for_scene(
            replace(_observer_spec(), use_gpu=True), {"observer": (8, 6), "hand_eye_preview": (8, 6)},
            lambda *a: None, defer_build=True, wait=False, timeout_s=30,
        )

    if isinstance(cause, EOFError):
        attempt()
        assert modes == ["forkserver", "spawn"]
    else:
        with pytest.raises(RuntimeError, match="startup"):
            attempt()
        assert modes == ["forkserver"]


def test_camera_worker_reports_a_dead_render_process() -> None:
    worker = CameraRenderWorker(
        _observer_spec(),
        {"observer": (8, 6)},
        lambda _stream, _frame: None,
    )
    try:
        worker._started = True
        worker._check_process_health()
        assert "observer" in worker.failure
        assert worker._ready_ok.is_set()
        assert worker.ready is False
    finally:
        worker.close()


def test_camera_edit_ack_reports_verified_build_revision(monkeypatch):
    import sys
    from unittest.mock import Mock
    from elesim_sim.vision.sim_camera import async_worker, convert

    monkeypatch.setitem(sys.modules, "genesis", Mock())
    monkeypatch.setattr(convert, "prepare_raster_converters", lambda **kwargs: None)
    # A different build result makes an echo of the requested digest detectable.
    builds = [(Mock(), None, {}, None, None, None, (), digest) for digest in ("", "b"*64)]
    monkeypatch.setattr(async_worker, "_build_camera_scene", Mock(side_effect=builds))
    commands, results = queue.Queue(), queue.Queue()
    commands.put(async_worker._CameraSceneEdit(7, "new/scene.json", "a"*64))
    commands.put(None)
    _camera_render_process_main(_observer_spec(), ("observer",), {}, commands, results, {},
                                threading.Event(), threading.Event())
    assert results.get_nowait() == {"type": "ready", "ok": True}
    assert results.get_nowait() == {
        "type": "scene_rebuilt", "epoch": 7, "revision": "b"*64, "ok": True}


def test_camera_first_frame_must_match_current_epoch(monkeypatch):
    delivered = []
    worker = CameraRenderWorker(_observer_spec(), {"observer": (2, 2)},
                                lambda name, frame: delivered.append(frame.seq))
    monkeypatch.setattr(worker, "_stream_ready", lambda name: True)

    def notify(epoch, origin="observer"):
        seq = worker.mailboxes["observer"].publish(
            np.zeros((2, 2, 3), np.uint8), None, captured_at=1.)
        worker._receive_message(dict(type="frame", stream="observer", sequence=seq,
                                     epoch=epoch, intrinsics=(1., 1., 1., 1., 2, 2)),
                                stream_hint=origin)
        return seq

    try:
        first = notify(0)
        assert worker.wait_for_frame("observer", timeout_s=.01)
        assert worker.bump_epoch() == 1
        for invalid in (0, 2, True, 1.5):
            notify(invalid)
        assert not worker.wait_for_frame("observer", timeout_s=.01)
        assert delivered == [first]
        assert worker.diagnostics()["last_frame_epoch"]["observer"] == 0
        current = notify(1)
        assert worker.wait_for_frame("observer", timeout_s=.01)
        assert delivered == [first, current]
        assert worker.diagnostics()["last_frame_epoch"]["observer"] == 1
        notify(1, "hand_eye_preview")
        assert "different render stream" in worker.failure
        assert delivered == [first, current]
    finally:
        worker.close()


def test_camera_worker_marks_frame_complete_after_dispatch_callback() -> None:
    worker: CameraRenderWorker
    completed_seen: list[int] = []

    def on_frame(_stream: str, _frame: object) -> None:
        completed_seen.append(worker._completed["observer"])

    worker = CameraRenderWorker(
        _observer_spec(),
        {"observer": (2, 2)},
        on_frame,
    )
    try:
        sequence = worker.mailboxes["observer"].publish(
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint16),
            captured_at=1.0,
        )
        worker._receive_message(
            {
                "type": "frame",
                "stream": "observer",
                "epoch": 0,
                "sequence": sequence,
                "depth_scale": 0.001,
                "intrinsics": (1.0, 1.0, 1.0, 1.0, 2, 2),
                "ts": 1.0,
            },
            stream_hint="observer",
        )
        assert completed_seen == [0]
        assert worker.diagnostics()["completed"]["observer"] == 1
    finally:
        worker.close()


def test_camera_worker_rejects_invalid_render_timing() -> None:
    worker = CameraRenderWorker(
        _observer_spec(),
        {"observer": (2, 2)},
        lambda _stream, _frame: None,
    )
    try:
        sequence = worker.mailboxes["observer"].publish(
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint16),
            captured_at=1.0,
        )
        worker._receive_message(
            {
                "type": "frame",
                "stream": "observer",
                "epoch": 0,
                "sequence": sequence,
                "depth_scale": 0.001,
                "intrinsics": (1.0, 1.0, 1.0, 1.0, 2, 2),
                "ts": 1.0,
                "render_ms": "invalid",
            },
            stream_hint="observer",
        )
        assert "invalid camera render timing" in worker.failure
        assert worker.diagnostics()["completed"]["observer"] == 0
    finally:
        worker.close()


def test_async_camera_submission_does_not_call_scene_camera() -> None:
    from types import SimpleNamespace
    class Worker:
        ready = True

        def __init__(self) -> None:
            self.submitted = []
            self.epochs = 0
            self.closed = False

        def submit(self, snapshot, streams):
            self.submitted.append((snapshot, streams))
            return True

        def bump_epoch(self):
            self.epochs += 1

        def close(self):
            self.closed = True

    worker = Worker()
    scene = SimScene(
        hand_eye_enabled=True,
        go2_entity=SimpleNamespace(get_pos=lambda:np.zeros(3),get_quat=lambda:np.array([1.,0.,0.,0.])),
        observer_enabled=True,
        observer_view=ObserverViewState.create(
            res=(64, 48),
            pos=(1.0, 2.0, 3.0),
            lookat=(0.0, 0.0, 0.0),
        ),
        camera_render_worker=worker,
    )
    assert scene.eye_camera is None
    assert scene.observer_camera is None
    scene.sim_target_xyz = np.array([0.8, 0.0, 0.2], dtype=float)

    scene.maybe_publish_camera(
        arm_q=(0.0, 0.0, 0.0, 0.0),
        max_hz=30.0,
        sim_time_s=0.0,
        force=True,
        depth_enabled=True,
    )
    scene.maybe_publish_observer_camera(
        max_hz=20.0,
        sim_time_s=0.0,
        force=True,
    )

    assert [entry[1] for entry in worker.submitted] == [
        ("hand_eye_preview",),
        ("observer",),
    ]
    assert all(entry[0].epoch == 0 for entry in worker.submitted)
    assert all(entry[0].target_position == (0.8, 0.0, 0.2) for entry in worker.submitted)
    scene.reset_environment()
    assert worker.epochs == 1
    scene.close_frame_dispatchers()
    assert worker.closed is True


def test_forced_observer_updates_stay_within_wall_clock_rate_limit(
    monkeypatch,
) -> None:
    class Worker:
        ready = True

        def __init__(self) -> None:
            self.submitted = []

        def submit(self, snapshot, streams):
            self.submitted.append((snapshot, streams))
            return True

    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    worker = Worker()
    scene = SimScene(
        observer_enabled=True,
        observer_view=ObserverViewState.create(
            res=(64, 48),
            pos=(1.0, 2.0, 3.0),
            lookat=(0.0, 0.0, 0.0),
        ),
        camera_render_worker=worker,
    )

    scene.maybe_publish_observer_camera(max_hz=20.0, sim_time_s=1.0, force=True)
    now[0] += 0.01
    scene.maybe_publish_observer_camera(max_hz=20.0, sim_time_s=1.0, force=True)
    assert len(worker.submitted) == 1

    # A forced update may bypass the frozen simulation-time deadline while
    # paused, but it still cannot flood the render worker faster than max_hz.
    now[0] += 0.05
    scene.maybe_publish_observer_camera(max_hz=20.0, sim_time_s=1.0, force=True)
    assert len(worker.submitted) == 2


def test_async_hand_eye_dispatch_publishes_rgbd_without_a_physics_camera() -> None:
    class Publisher:
        def __init__(self) -> None:
            self.frames = []

        def publish(self, frame) -> None:
            self.frames.append(frame)

    frame = object()
    publisher = Publisher()
    scene = SimScene(
        hand_eye_enabled=True,
        camera_publisher=publisher,
    )

    scene._on_async_frame("hand_eye_preview", frame)

    assert scene.eye_camera is None
    assert publisher.frames == [frame]


def test_async_observer_commands_update_snapshot_without_a_physics_camera() -> None:
    view = ObserverViewState.create(
        res=(640, 480),
        pos=(0.0, -2.0, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )
    scene = SimScene(observer_enabled=True, observer_view=view)
    original = (view.pos, view.lookat)

    view.apply_operator_command("pan", {"dx": 0.1, "dy": -0.2})
    snapshot = scene._camera_state_snapshot(arm_q=None, sim_time_s=0.0)

    assert scene.observer_camera is None
    assert (view.pos, view.lookat) != original
    assert snapshot.observer_pos == view.pos
    assert snapshot.observer_lookat == view.lookat


def test_visualizer_refresh_is_rate_limited_when_legacy_step_refresh_is_off(monkeypatch) -> None:
    class Visualizer:
        def __init__(self) -> None:
            self.calls = []

        def update(self, **kwargs):
            self.calls.append(kwargs)

    class Scene:
        visualizer = Visualizer()

        def step(self, **_kwargs):
            return None

    clock = [100.0]
    monkeypatch.setattr("elesim_sim.runtime.time.monotonic", lambda: clock[0])
    genesis_scene = Scene()
    scene = SimScene(
        scene=genesis_scene,
        update_visualizer_on_step=False,
        visualizer_max_hz=10.0,
    )

    scene.step()
    assert genesis_scene.visualizer.calls == [{"force": False, "auto": True}]

    clock[0] = 100.01
    scene.step()
    assert len(genesis_scene.visualizer.calls) == 1

    clock[0] = 100.11
    scene.step()
    assert len(genesis_scene.visualizer.calls) == 2


def test_deferred_viewer_retries_busy_draw_and_syncs_paused_edits(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def refresh(*, wait, advanced, markers):
        calls.append((wait, advanced))
        return wait or not advanced

    viewer = SimpleNamespace(defer_rigid_viewer_sync=True, refresh_rigid_viewer=refresh)
    scene = SimScene(scene=SimpleNamespace(visualizer=viewer),
                     update_visualizer_on_step=False, visualizer_max_hz=10.0)
    clock = iter([100., 100.11, 100.12, 100.21, 100.22, 100.32])
    monkeypatch.setattr("elesim_sim.runtime.time.monotonic", lambda: next(clock))
    for _ in range(4):
        scene.update_visualizer_if_due()
    scene.update_visualizer_if_due(advanced=False)
    scene.update_visualizer_if_due(advanced=False)
    assert calls == [(True, True), (False, True), (False, True), (True, True), (False, False)]


@pytest.mark.skipif(
    os.environ.get("ELESIM_RUN_ASYNC_CAMERA_INTEGRATION") != "1",
    reason="real Genesis camera worker smoke is opt-in",
)
def test_real_async_camera_worker_delivers_latest_observer_frame() -> None:
    """Exercise the process boundary with a small visual-only arm scene."""

    urdf = MODEL_ROOT / "arm.urdf"
    assert urdf.is_file()
    received: list[object] = []
    ready = threading.Event()

    def on_frame(_stream: str, frame: object) -> None:
        received.append(frame)
        ready.set()

    worker = CameraRenderWorker(
        CameraRenderSpec(
            urdf_path=str(urdf),
            robot_pos=(0.0, 0.0, 0.0),
            robot_euler_deg=(0.0, 0.0, 0.0),
            use_gpu=False,
            gpu_convert=False,
            dt=0.02,
            gravity=(0.0, 0.0, 0.0),
            substeps=1,
            floor=True,
            observer_width=64,
            observer_height=48,
        ),
        {"observer": (64, 48)},
        on_frame,
    )
    try:
        worker.start(timeout_s=120.0)
        assert worker.submit(
            CameraStateSnapshot(
                epoch=0,
                sim_step=1,
                sim_time_s=0.02,
                observer_pos=(1.0, 1.0, 1.0),
                observer_lookat=(0.0, 0.0, 0.0),
            ),
            ("observer",),
        )
        assert ready.wait(timeout=60.0), worker.diagnostics()
        assert worker.wait_for_frame("observer", timeout_s=2.), worker.diagnostics()
        frame = received[-1]
        assert frame.color_bgr.shape == (48, 64, 3)
        assert frame.depth_raw.shape == (48, 64)
        assert worker.diagnostics()["completed"]["observer"] >= 1
    finally:
        worker.close()


@pytest.mark.skipif(
    os.environ.get("ELESIM_RUN_ASYNC_CAMERA_INTEGRATION") != "1",
    reason="real Genesis camera worker smoke is opt-in",
)
def test_real_async_camera_workers_keep_hand_eye_and_observer_live() -> None:
    """Both streams must render after a large visual-state change.

    This deliberately uses the combined robot only for the observer.  The
    hand-eye process receives the same snapshot but is built from arm.urdf;
    the two cold Genesis scenes and their render deadlines are independent.
    """

    root = MODEL_ROOT
    arm_urdf = root / "arm.urdf"
    robot_urdf = root / "robot.urdf"
    calibration = CALIBRATION_ROOT / "zed_mini.hand_eye.json"
    arm_names = movable_urdf_joint_names(str(arm_urdf))
    robot_names = movable_urdf_joint_names(str(robot_urdf))
    received: dict[str, int] = {"hand_eye_preview": 0, "observer": 0}
    received_frames: dict[str, list[object]] = {
        "hand_eye_preview": [],
        "observer": [],
    }
    received_events = {name: threading.Event() for name in received}

    def on_frame(stream: str, frame: object) -> None:
        received[stream] += 1
        received_frames[stream].append(frame)
        received_events[stream].set()

    worker = CameraRenderWorker.start_for_scene(
        CameraRenderSpec(
            urdf_path=str(robot_urdf),
            robot_pos=(0.0, 0.0, 0.42),
            robot_euler_deg=(0.0, 0.0, 0.0),
            use_gpu=True,
            gpu_convert=True,
            dt=0.02,
            gravity=(0.0, 0.0, -9.81),
            substeps=1,
            floor=True,
            hand_eye_config=str(calibration),
            hand_eye_width=64,
            hand_eye_height=48,
            observer_width=64,
            observer_height=48,
            hand_eye_urdf_path=str(arm_urdf),
            hand_eye_robot_pos=(0.35, 0.0, 0.50),
            hand_eye_robot_euler_deg=(0.0, 0.0, 0.0),
            hand_eye_robot_joint_names=arm_names,
            robot_joint_names=robot_names,
            target_enable=True,
            target_xyz=(1.15, 0.0, 0.50),
            target_radius=0.08,
        ),
        {"hand_eye_preview": (64, 48), "observer": (64, 48)},
        on_frame,
        defer_build=False, wait=True, timeout_s=180.0,
    )
    try:
        assert worker.diagnostics()["alive"] is True
        assert set(worker.diagnostics()["ready_streams"]) == {
            "hand_eye_preview",
            "observer",
        }
        snapshot = CameraStateSnapshot(
            epoch=0,
            sim_step=1,
            sim_time_s=0.02,
            capture_time_s=1000.,
            arm_q=(0.0, 0.0, 0.0, 0.0),
            robot_joint_positions=tuple(0.0 for _ in robot_names),
            root_pos=(0.0, 0.0, 0.42),
            root_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            hand_eye_robot_joint_positions=tuple(0.0 for _ in arm_names),
            hand_eye_root_pos=(0.35, 0.0, 0.50),
            hand_eye_root_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            target_position=(1.15, 0.0, 0.50),
            observer_pos=(1.0, 1.0, 1.0),
            observer_lookat=(0.0, 0.0, 0.0),
        )
        assert worker.submit(snapshot, ("hand_eye_preview", "observer"))
        for stream, event in received_events.items():
            assert event.wait(timeout=60.0), (stream, worker.diagnostics())
        assert all(count >= 1 for count in received.values())
        for stream, frames in received_frames.items():
            frame = frames[-1]
            color = np.asarray(getattr(frame, "color_bgr"), dtype=np.uint8)
            assert color.shape == (48, 64, 3)
            assert int(np.ptp(color)) > 0, (stream, worker.diagnostics())
            assert getattr(frame, "camera_world_origin", None) is not None
            # Rendering can finish long after the measured pose snapshot.
            assert frame.ts==1000.

        # Move both visual trees substantially and ensure the latest-only
        # queues do not leave either stream stuck on its first frame.
        for event in received_events.values():
            event.clear()
        snapshot = CameraStateSnapshot(
            epoch=0,
            sim_step=2,
            sim_time_s=0.04,
            arm_q=(0.12, -0.18, 0.35, -0.25),
            robot_joint_positions=tuple(0.2 for _ in robot_names),
            root_pos=(0.8, -0.4, 0.65),
            root_quat_wxyz=(0.9238795, 0.0, 0.0, 0.3826834),
            hand_eye_robot_joint_positions=tuple(-0.3 for _ in arm_names),
            hand_eye_root_pos=(1.15, -0.4, 0.73),
            hand_eye_root_quat_wxyz=(0.9238795, 0.0, 0.0, 0.3826834),
            target_position=(1.75, -0.4, 0.73),
            observer_pos=(2.0, -1.0, 1.5),
            observer_lookat=(0.8, -0.4, 0.6),
        )
        assert worker.submit(snapshot, ("hand_eye_preview", "observer"))
        for stream, event in received_events.items():
            assert event.wait(timeout=60.0), (stream, worker.diagnostics())
        # The receiver increments completed only after our callback returns.
        deadline = time.monotonic() + 2.
        while min(worker.diagnostics()["completed"].values()) < 2 and time.monotonic() < deadline:
            time.sleep(.005)
        diagnostics = worker.diagnostics()
        assert diagnostics["completed"]["hand_eye_preview"] >= 2, diagnostics
        assert diagnostics["completed"]["observer"] >= 2, diagnostics
        for stream, frames in received_frames.items():
            assert len(frames) >= 2
            first = np.asarray(getattr(frames[0], "color_bgr"), dtype=np.uint8)
            latest = np.asarray(getattr(frames[-1], "color_bgr"), dtype=np.uint8)
            assert int(np.count_nonzero(first != latest)) > 0, (stream, diagnostics)
    finally:
        worker.close()


@pytest.mark.parametrize("depth", [False, True])
def test_hand_eye_render_slot_respects_depth_setting(depth):
    from dataclasses import replace

    spec = replace(_observer_spec(), hand_eye_depth=depth)
    frames = []
    worker = CameraRenderWorker(spec, {"observer": (4, 3), "hand_eye_preview": (4, 3)},
                                lambda name, frame: frames.append(frame))
    try:
        assert worker.mailboxes["observer"]._depth is None
        mailbox = worker.mailboxes["hand_eye_preview"]
        assert (mailbox._depth is not None) == depth
        color = np.full((3, 4, 3), 23, np.uint8)
        if depth:
            with pytest.raises(ValueError, match="missing depth"):
                mailbox.publish(color, None, captured_at=1.)
        pixels = np.full((3, 4), 1000, np.uint16) if depth else None
        seq = mailbox.publish(color, pixels, captured_at=2.)
        worker._receive_message(dict(type="frame", stream="hand_eye_preview", sequence=seq,
                                     epoch=0, intrinsics=(2., 2., 1.5, 1., 4, 3)),
                                stream_hint="hand_eye_preview")
        frame, = frames
        np.testing.assert_array_equal(frame.color_bgr, color)
        np.testing.assert_array_equal(frame.depth_raw, 1000 if depth else 0)
        if not depth:
            assert frame.depth_raw.strides == (0, 0)
    finally:
        worker.close()


def test_observer_mailbox_skips_depth_and_drops_overwritten_pixels(monkeypatch):
    mailbox = SharedRgbdMailbox.create(mp.get_context("fork"), width=4, height=3, with_depth=False)
    assert mailbox._depth is None
    mailbox.publish(np.zeros((3, 4, 3), np.uint8), None, captured_at=4.)
    color, depth, seq, stamp = mailbox.latest(expected_sequence=1)
    assert color.shape == (3, 4, 3) and seq == 1 and stamp == 4.
    assert depth.shape == (3, 4) and depth.strides == (0, 0) and not depth.any()

    def unexpected_copy(*args, **kwargs):
        raise AssertionError("a stale notification accessed shared pixels")

    monkeypatch.setattr(np, "frombuffer", unexpected_copy)
    assert mailbox.latest(expected_sequence=0) == (None, None, 1, 4.)


def test_measured_camera_snapshots_share_one_encoder_sample_with_arm_feedback():
    from types import SimpleNamespace as NS
    from elesim_protocol import SimQ

    names = ("linear", "roll", "bend")
    requests, lookups = [], []

    def get_joint(name):
        lookups.append(name)
        return NS(dofs_idx_local=names.index(name))

    def get_dofs_position(*, dofs_idx_local):
        requests.append(dofs_idx_local)
        return np.array([-.07, .2, -.3])[dofs_idx_local]

    entity = NS(get_joint=get_joint, get_dofs_position=get_dofs_position,
                get_pos=lambda: np.zeros(3), get_quat=lambda: np.array([1., 0., 0., 0.]))
    mover = NS(entity=entity, joint_names=names,
               four_dof_q=lambda values: SimQ(*values, values[-1]))
    scene = SimScene(mover=mover, go2_entity=entity, camera_joint_names=("roll",))
    for i in range(2):
        snapshot = scene._camera_state_snapshot(arm_q=(0., 0., 0., 0.), sim_time_s=float(i))
        assert snapshot.robot_joint_positions == (.2,)
        assert snapshot.arm_q == (-.07, .2, -.3, -.3)
    assert lookups == ["roll", "linear", "bend"] and len(requests) == 2


def test_coincident_render_deadlines_share_one_measured_snapshot():
    from unittest.mock import Mock

    scene = SimScene.__new__(SimScene)
    scene.hand_eye_enabled = scene.observer_enabled = True
    scene.camera_render_worker = Mock()
    scene.camera_render_worker.submit.return_value = True
    scene.scene_section = None
    scene._render_mock_snapshot = {}
    scene._camera_state_snapshot = Mock(side_effect=[object(), object()])
    scene._last_camera_publish_t = scene._last_observer_camera_publish_t = 0.
    scene._next_camera_publish_sim_t = scene._next_observer_camera_publish_sim_t = 0.
    capture = scene._shared_camera_snapshot()
    arm = (.01, .1, .2, .3)
    assert scene.maybe_publish_camera(arm_q=arm, max_hz=20., sim_time_s=1., snapshot_factory=capture)
    assert scene.maybe_publish_observer_camera(max_hz=20., sim_time_s=1., snapshot_factory=capture)
    scene._camera_state_snapshot.assert_called_once_with(arm_q=arm, sim_time_s=1., mock_snapshot={})
    hand, observer = scene.camera_render_worker.submit.call_args_list
    assert hand.args[0] is observer.args[0]
    capture = scene._shared_camera_snapshot()
    assert not scene.maybe_publish_camera(arm_q=arm, max_hz=20., sim_time_s=1., snapshot_factory=capture)
    scene._last_observer_camera_publish_t -= 1.  # The observer wall deadline has elapsed.
    assert scene.maybe_publish_observer_camera(max_hz=20., sim_time_s=1., force=True, snapshot_factory=capture)
    assert scene._camera_state_snapshot.call_args.kwargs['arm_q'] is None


def test_render_startup_error_wakes_waiter_without_reporting_ready():
    from unittest.mock import Mock

    worker = CameraRenderWorker.__new__(CameraRenderWorker)
    worker._lock = threading.Lock()
    worker._started = True
    worker._failure = ""
    worker._editing = False
    worker._ready_ok = threading.Event()
    process_state = Mock()
    process_state.process.is_alive.return_value = True
    worker._processes = {"observer": process_state}
    worker._receive_message({"type": "ready", "ok": False, "error": "renderer unavailable"},
                            stream_hint="observer")
    assert worker._ready_ok.is_set()
    assert not worker.wait_ready(timeout_s=.1)
    assert worker.failure == "renderer unavailable"


@pytest.mark.parametrize("fail", [False, True])
def test_install_render_builds_one_disposable_scene_without_publishing(monkeypatch, fail):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from elesim_sim.vision.sim_camera import async_worker

    spec = SimpleNamespace(use_gpu=True, gpu_convert=False, hand_eye_rgb=True, hand_eye_depth=True)
    gs = SimpleNamespace(gpu="gpu", cpu="cpu", init=Mock())
    scene, view, eye = Mock(), Mock(), Mock()
    build = Mock(return_value=(scene, None, {}, None, eye, view, (), ""))
    monkeypatch.setattr(async_worker, "_build_camera_scene", build)
    if fail:
        eye.capture.side_effect = RuntimeError("render failed")
        with pytest.raises(RuntimeError, match="render failed"):
            async_worker.warm_render_cache(gs, spec, observer=True, hand_eye=True)
    else:
        async_worker.warm_render_cache(gs, spec, observer=True, hand_eye=True)
    gs.init.assert_called_once_with(backend="cpu", logging_level="warning")
    build.assert_called_once_with(gs, spec, ("observer", "hand_eye_preview"), {})
    view.capture.assert_called_once_with(prefer_gpu=False, force_render=True)
    eye.capture.assert_called_once_with(rgb_enabled=True, depth_enabled=True, prefer_gpu=False,
                                        force_render=True)
    scene.destroy.assert_called_once_with()
    scene.step.assert_not_called()


@pytest.mark.parametrize("pipes", [True, False])
def test_receive_loop_drains_both_channels_and_detects_idle_exit(pipes):
    from types import SimpleNamespace

    context = mp.get_context("spawn")
    make_queue = context.Queue if pipes else queue.Queue
    sentinel, signal = context.Pipe(duplex=False)
    live = threading.Event()
    live.set()
    active = SimpleNamespace(sentinel=sentinel.fileno(), is_alive=live.is_set, exitcode=3)
    state = SimpleNamespace(process=active, ready=threading.Event(), stop=threading.Event(),
                            results=make_queue(2), frame_results=make_queue(1))
    worker = CameraRenderWorker.__new__(CameraRenderWorker)
    worker._processes = {"observer": state}
    worker._started = True
    worker._closed = False
    worker._lock = threading.Lock()
    worker._ready_streams = set()
    worker._ready_ok = threading.Event()
    state.ready.set()
    received = queue.Queue()
    errors = queue.Queue()
    worker._receive_message = lambda msg, stream_hint: received.put((stream_hint, msg))
    worker._set_failure = errors.put
    receiver = threading.Thread(target=worker._receive_loop, daemon=True)
    receiver.start()
    try:
        assert worker._ready_ok.wait(2.)
        for channel, value in ((state.results, "edit"), (state.frame_results, "frame")):
            channel.put_nowait(value)
            assert received.get(timeout=2.) == ("observer", value)
        live.clear()
        signal.close()
        assert "observer (exitcode=3)" in errors.get(timeout=2.)
        state.results.put_nowait("error")
        assert received.get(timeout=2.) == ("observer", "error")
    finally:
        worker._closed = True
        receiver.join(1.)
        signal.close()
        sentinel.close()
        if pipes:
            for channel in (state.results, state.frame_results):
                channel.close()
                channel.join_thread()
    assert not receiver.is_alive()


def test_receiver_waits_for_frame_control_or_exit_before_probing_queues(monkeypatch):
    import select
    from unittest.mock import Mock

    if not hasattr(select, "poll"):
        pytest.skip("requires descriptor polling")
    worker = CameraRenderWorker.__new__(CameraRenderWorker)
    state = Mock()
    state.results._reader.fileno.return_value = 11
    state.frame_results._reader.fileno.return_value = 12
    state.process.sentinel = 13
    state.results.get_nowait.side_effect = AssertionError("unexpected idle read")
    state.frame_results.get_nowait.side_effect = AssertionError("unexpected idle read")
    worker._processes = {"observer": state}
    worker._ready_ok = threading.Event()
    worker._closed = False
    worker._check_process_health = Mock(side_effect=worker._ready_ok.set)
    poller = Mock()

    def poll(timeout):
        if worker._ready_ok.is_set():
            worker._closed = True
        return []

    poller.poll.side_effect = poll
    monkeypatch.setattr(select, "poll", lambda: poller)
    worker._receive_loop()
    assert {call.args[0] for call in poller.register.call_args_list} == {11, 12, 13}
    worker._check_process_health.assert_called_once()
    state.results.get_nowait.assert_not_called()
    state.frame_results.get_nowait.assert_not_called()
