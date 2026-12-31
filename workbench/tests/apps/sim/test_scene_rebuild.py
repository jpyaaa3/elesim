import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from elesim_protocol.environment_artifact import FILES, MATERIAL
from elesim_protocol.scene_artifact import validate_obj
from elesim_sim.simulation.scene_artifact import (
    add_scene_artifact, bind_floor, scene_floor_recipe, verify_scene_revision,
)
from elesim_sim.simulation.scene_rebuild import (
    SceneRebuilder, SceneRollbackError, load_candidate, warmup_mesh_bytes,
)
from workbench.tests.protocol.test_environment_artifact import fixture as environment_fixture


class Entity:
    n_dofs = 1

    def __init__(self, name, **kwargs):
        self.name = name
        self.desc = NS(morphs=(kwargs.get("morph"),), material=kwargs.get("material"),
            surface=kwargs.get("surface"), visualize_contact=False)
        self.q, self.v = [0.], [0.]
        if getattr(kwargs.get('morph'), 'fixed', False):
            self.n_dofs, self.q, self.v = 0, [], []
        self.pos, self.quat = [0.,0.,0.], [1.,0.,0.,0.]
        self.props = {key: [1.] for key in ("kp", "kv", "damping", "armature", "frictionloss")}

    def get_qpos(self): return self.q
    def get_dofs_velocity(self): return self.v
    def set_qpos(self, q): self.q = q.copy()
    def set_dofs_velocity(self, v): self.v = v.copy()
    def get_pos(self): return self.pos
    def get_quat(self): return self.quat
    def set_pos(self, value): self.pos = value.copy()
    def set_quat(self, value): self.quat = value.copy()
    def __getattr__(self, key):
        if key.startswith("get_dofs_"):
            return lambda: self.props[key[9:]]
        if key.startswith("set_dofs_"):
            return lambda value: self.props.__setitem__(key[9:], value.copy())
        raise AttributeError(key)


class Scene:
    is_built = True

    def __init__(self): self.entities = [Entity("robot", morph=object())]
    def add_entity(self, morph, *, name):
        self.entities.append(Entity(name, morph=morph))
        return self.entities[-1]

    def get_entity(self, name): return next(e for e in self.entities if e.name == name)
    def step(self): self.editor.apply()


class Editor:
    def __init__(self, scene): self.scene = scene; scene.editor = self; self._rebuild_pending = False
    def rebuild(self, *, entities_kwargs): self.kwargs = entities_kwargs; self._rebuild_pending = True
    def apply(self):
        self.scene.entities = [Entity(name, **kwargs) for name, kwargs in self.kwargs.items()]
        self._rebuild_pending = False


def fixture():
    scene = Scene()
    old = scene.entities[0]
    old.q, old.v, old.props['kp'] = [1.2], [.3], [9.]
    gs = NS(morphs=NS(Mesh=lambda **kwargs: NS(**kwargs)))
    rebuilder = SceneRebuilder(scene, gs, editor_factory=Editor)
    artifact = NS(objects=[NS(object_id="apple", mesh_file=Path("apple.obj"))])
    return scene, old, rebuilder, artifact


def _environment(root, revision=1):
    """A world-space textured triangle with a closed, hidden collision shell."""
    world = np.eye(4)
    world[0, 3] = 1.
    raw = dict(schema_version=2, scene_id="room", frame_id="world", units="m", axes="Z-up",
               files={}, world_from_map=world.tolist(), alignment="measured", map_revision=revision,
               sensor="lidar", calibration_id="rig", collision_thickness_m=.01)
    vertices = b"v 1 0 1\nv 2 0 1\nv 1 1 1\n"
    visual = (b"mtllib environment.mtl\n" + vertices + b"vt 0 0\nvt 1 0\nvt 0 1\n"
              b"usemtl environment\nf 1/1 2/2 3/3\n")
    shell = (vertices + b"v 1 0 0.99\nv 2 0 0.99\nv 1 1 0.99\n"
             b"f 1 2 3\nf 6 5 4\nf 2 1 4\nf 2 4 5\nf 3 2 5\nf 3 5 6\nf 1 3 6\nf 1 6 4\n")
    trajectory = dict(world_from_body=[world.tolist()], world_from_camera=None, timestamps=None)
    atlas = cv2.imencode(".png", np.full((2, 2, 3), 127, np.uint8))[1].tobytes()
    files = dict(visual=visual, material=MATERIAL, atlas=atlas, collision=shell,
                 observed=bytes([1]), trajectory=json.dumps(trajectory).encode())
    for role, data in files.items():
        name = FILES[role][0]
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        raw["files"][role] = dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest = root / "scene.json"
    manifest.write_text(json.dumps(raw))
    return manifest, hashlib.sha256(manifest.read_bytes()).hexdigest()


def _inspection_environment(root, revision=1):
    root.mkdir(exist_ok=True)
    path = environment_fixture(root, inspection=True)
    raw = json.loads(path.read_text())
    raw["world_from_map"][0][3] = 1.
    raw["map_revision"] = revision
    path.write_text(json.dumps(raw))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("bundle", [_environment, _inspection_environment])
def test_environment_import_separates_render_and_collision_at_the_same_revision(tmp_path, bundle):
    path, revision = bundle(tmp_path)
    scene, _, edit, _ = fixture()
    artifact, entities = add_scene_artifact(scene, edit.genesis, path)
    assert artifact.revision == revision
    assert scene_floor_recipe(True, path, replica_revision=revision) == (False, revision)
    visual = entities["environment_visual"].desc.morphs[0]
    shell = entities["environment_collision"].desc.morphs[0]
    assert visual.file == str(artifact.visual_file) and visual.visualization and not visual.collision
    assert shell.file == str(artifact.collision_file) and not shell.visualization and shell.collision
    assert not shell.group_by_material and not shell.merge_submeshes_for_collision
    rendered = {"environment_visual": visual}
    if bundle is _inspection_environment:
        detail = entities["environment_inspection"].desc.morphs[0]
        assert detail.file == str(tmp_path / "inspection/environment.obj")
        assert detail.visualization and not detail.collision
        rendered["environment_inspection"] = detail
    assert set(entities) == {*rendered, "environment_collision"}
    for morph in (*rendered.values(), shell):
        assert morph.fixed and morph.file_meshes_are_zup and morph.scale == 1.
        assert morph.pos == (0., 0., 0.) and not morph.align
        assert not morph.decimate and not morph.convexify and morph.watertighten is None
    for _ in ("observer", "hand_eye_preview"):
        _, replica = add_scene_artifact(Scene(), edit.genesis, path,
                                        collision=False, expected_revision=revision)
        assert {key: e.desc.morphs[0] for key, e in replica.items()} == rendered


def test_environment_owns_floor_in_physics_and_cameras_with_pinned_revision(tmp_path):
    path, revision = _environment(tmp_path)
    for enabled in (True, False):
        assert scene_floor_recipe(enabled, path) == (False, revision)
        assert scene_floor_recipe(enabled, path, replica_revision=revision) == (False, revision)
        assert scene_floor_recipe(enabled, "") == (enabled, "")
        with pytest.raises(ValueError, match="revision"):
            scene_floor_recipe(enabled, path, replica_revision="")
    _environment(tmp_path, revision=2)
    with pytest.raises(ValueError, match="revision"):
        scene_floor_recipe(True, path, replica_revision=revision)


def test_camera_rebuild_does_not_reuse_cached_plane_in_environment(tmp_path, monkeypatch):
    from dataclasses import replace
    from elesim_sim.vision import render_device
    from elesim_sim.vision.sim_camera.async_worker import CameraRenderSpec, _build_camera_scene

    monkeypatch.setattr(render_device, "check_camera_renderer", lambda *args, **kwargs: None)
    path, revision = _environment(tmp_path)

    class Renderer:
        def __init__(self, **kwargs):
            self.visualizer = NS(rasterizer=NS(_renderer=object()))
            self._sim = NS(_add_entity=self.add_entity)
            self.morphs = []

        def add_entity(self, desc, **kwargs):
            self.morphs.append(desc)
            return NS(desc=desc)

        def build(self): pass
        def destroy(self): pass

    gs = NS(Scene=Renderer, morphs=NS(Plane=lambda: "plane", URDF=lambda **kw: "robot",
            Mesh=lambda **kw: "collision" if kw["collision"] else "visual"),
            options=NS(SimOptions=dict, RigidOptions=dict, ViewerOptions=dict))
    spec = CameraRenderSpec(urdf_path="visual.urdf", robot_pos=(0., 0., 0.),
        robot_euler_deg=(0., 0., 0.), use_gpu=False, gpu_convert=False,
        dt=.01, gravity=(0., 0., 0.), substeps=1, floor=True)
    room = replace(spec, scene_manifest=str(path), scene_revision=revision)
    detailed_path, detailed_revision = _inspection_environment(tmp_path / "detail")
    detailed = replace(spec, scene_manifest=str(detailed_path), scene_revision=detailed_revision)
    descriptions = {}
    for candidate, expected in [(spec, ["plane", "robot"]), (room, ["robot", "visual"]),
                                (detailed, ["robot", "visual", "visual"]),
                                (room, ["robot", "visual"]),
                                (spec, ["plane", "robot"])]:
        renderer = _build_camera_scene(gs, candidate, (), descriptions)[0]
        assert renderer.morphs == expected


@pytest.mark.parametrize("cold_environment", [False, True])
def test_environment_replaces_default_plane_and_restores_it_after_clear_or_rollback(
        tmp_path, cold_environment):
    class Plane:
        fixed = True

    scene, _, edit, objects = fixture()
    gs = edit.genesis
    gs.morphs.Plane = Plane
    path, _ = _environment(tmp_path)
    if cold_environment:
        room, handles = add_scene_artifact(scene, gs, path)
    else:
        scene.add_entity(Plane(), name="plane")
        room, handles = verify_scene_revision(path), {}
    edit = SceneRebuilder(scene, gs, handles, editor_factory=Editor, floor_enabled=True)
    state = NS(scene=scene, go2=NS(_home_gait=NS(floor=None)), floor_link_indices=(123,))

    def rebind():
        for entity in scene.entities:
            entity.links = [NS(idx=1)]
            entity.set_friction = lambda value, e=entity: setattr(e, "friction", value)
        support = bind_floor(state, gs, enabled=True, friction=.02)
        assert support.friction == .02 and state.go2._home_gait.floor is support
        assert len([e for e in scene.entities if isinstance(e.desc.morphs[0], Plane)
                    or e.name == "scene_environment_collision"]) == 1

    def replace(candidate, fail=False):
        def cameras(artifact, entities):
            if fail and entities is not None:
                raise RuntimeError("render failure")
        edit.replace(candidate, rebind=rebind, cameras=cameras)

    replace(room)
    assert state.floor_link_indices == ()
    assert state.go2._home_gait.floor is scene.get_entity("scene_environment_collision")
    assert edit.base_names == ("robot",)
    with pytest.raises(RuntimeError, match="previous scene restored"):
        replace(None, fail=True)
    assert state.go2._home_gait.floor is scene.get_entity("scene_environment_collision")
    assert state.floor_link_indices == ()
    replace(None)
    assert isinstance(state.go2._home_gait.floor.desc.morphs[0], Plane)
    assert state.floor_link_indices == (1,) and len(edit.base_names) == 2
    with pytest.raises(RuntimeError, match="previous scene restored"):
        replace(room, fail=True)
    assert isinstance(state.go2._home_gait.floor.desc.morphs[0], Plane)
    replace(room)
    replace(objects)
    assert isinstance(state.go2._home_gait.floor.desc.morphs[0], Plane)
    assert scene.get_entity("scene_apple")


@pytest.mark.parametrize("bundle,atlas", [
    (_environment, FILES["atlas"][0]), (_inspection_environment, "inspection/atlas_000.png"),
])
def test_environment_revision_checks_precede_construction_and_detect_mutation(tmp_path, bundle, atlas):
    path, revision = bundle(tmp_path)
    scene, _, edit, _ = fixture()
    for expected in ("", "b" * 64):
        with pytest.raises(ValueError, match="revision"):
            add_scene_artifact(scene, edit.genesis, path, collision=False, expected_revision=expected)
        with pytest.raises(ValueError, match="revision"):
            load_candidate(tmp_path, "scene.json", expected)
    assert len(scene.entities) == 1

    def change_atlas(*args, **kwargs):
        (tmp_path / atlas).write_bytes(b"changed")

    scene.add_entity = change_atlas
    with pytest.raises(ValueError, match="atlas"):
        add_scene_artifact(scene, edit.genesis, path, collision=False, expected_revision=revision)


@pytest.mark.parametrize("old_bundle,new_bundle", [
    (_environment, _environment), (_environment, _inspection_environment),
    (_inspection_environment, _environment),
])
def test_rebuild_restores_previous_environment_entities_after_camera_failure(
        tmp_path, old_bundle, new_bundle):
    old_path, _ = old_bundle(tmp_path / "old")
    path, revision = new_bundle(tmp_path / "new", revision=2)
    scene, _, edit, _ = fixture()
    previous, handles = add_scene_artifact(scene, edit.genesis, old_path)
    edit = SceneRebuilder(scene, edit.genesis, handles, editor_factory=Editor)
    artifact = load_candidate(tmp_path, "new/scene.json", revision)
    calls = []

    def camera(candidate, entities):
        calls.append(candidate)
        if candidate:
            expected = {"environment_visual", "environment_collision"}
            if new_bundle is _inspection_environment:
                expected.add("environment_inspection")
            assert set(entities) == expected
            assert entities["environment_collision"].desc.morphs[0].file == str(candidate.collision_file)
            raise RuntimeError("renderer failed")

    with pytest.raises(RuntimeError, match="previous scene restored: renderer failed"):
        edit.replace(artifact, rebind=lambda: None, cameras=camera,
                     validate=lambda: verify_scene_revision(path, revision))
    assert calls == [artifact, None]
    assert {e.name for e in scene.entities} == {"robot", *(e.name for e in handles.values())}
    for key, entity in handles.items():
        assert scene.get_entity(entity.name).desc.morphs == entity.desc.morphs
    assert scene.get_entity("scene_environment_visual").desc.morphs[0].file == str(previous.visual_file)
    edit.replace(None, rebind=lambda: None, cameras=lambda *args: None)
    assert [e.name for e in scene.entities] == ["robot"]


@pytest.mark.parametrize("version", [True, 2., "2", 3., "3", 4])
def test_scene_dispatch_refuses_ambiguous_or_unknown_schema(tmp_path, version):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"schema_version": version}))
    with pytest.raises(ValueError, match="unsupported"):
        verify_scene_revision(path)


def test_rebuild_changes_handles_and_restores_state_and_gains_after_rebind():
    scene, old, edit, artifact = fixture()
    seen = []
    def rebind():
        current = scene.get_entity('robot')
        seen.append(current)
        current.q, current.props['kp'] = [-9.], [0.]
    entities, elapsed = edit.replace(artifact, rebind=rebind, cameras=lambda a, e: None)
    assert scene.get_entity('robot') is not old and seen == [scene.get_entity('robot')]
    assert scene.get_entity('robot').q == [1.2]
    assert scene.get_entity('robot').v == [.3]
    assert scene.get_entity('robot').props['kp'] == [9.]
    assert list(entities) == ['apple'] and elapsed >= 0
    edit.replace(None, rebind=lambda: None, cameras=lambda a, e: None)
    assert [e.name for e in scene.entities] == ['robot']


def test_camera_failure_restores_old_revision_state_and_bindings():
    scene, old, edit, artifact = fixture()
    calls = []
    def cameras(value, entities):
        calls.append((value, entities))
        if value is artifact: raise RuntimeError('camera startup failed')
    with pytest.raises(RuntimeError, match='previous scene restored'):
        edit.replace(artifact, rebind=lambda: None, cameras=cameras)
    assert [item[0] for item in calls] == [artifact, None]
    assert calls[-1] == (None, None)
    assert [e.name for e in scene.entities] == ['robot']
    assert scene.get_entity('robot').q == [1.2]
    assert set(edit.current_kwargs) == {'robot'}


@pytest.mark.parametrize('rollback',[False,True])
def test_moved_fixed_roots_survive_rebuild_and_rollback(rollback):
    scene = Scene()
    scene.entities.append(Entity('target',morph=NS(fixed=True)))
    for entity in scene.entities:
        entity.pos, entity.quat = [1.,2.,3.], [.5,.5,.5,.5]
    edit = SceneRebuilder(scene,NS(),editor_factory=Editor)
    failed = []
    def cameras(*_values):
        if rollback and not failed:
            failed.append(True)
            raise RuntimeError('candidate frame failed')
    if rollback:
        with pytest.raises(RuntimeError,match='previous scene restored'):
            edit.replace(None,rebind=lambda:None,cameras=cameras)
    else:
        edit.replace(None,rebind=lambda:None,cameras=cameras)
    for entity in scene.entities:
        assert entity.get_pos() == [1.,2.,3.]
        assert entity.get_quat() == [.5,.5,.5,.5]


def test_session_loss_during_build_rolls_back_and_never_activates_candidate():
    scene, old, edit, artifact = fixture()
    valid = [True]
    calls = []
    def rebind(): valid[0] = False
    with pytest.raises(RuntimeError, match='session changed'):
        edit.replace(artifact, rebind=rebind, cameras=lambda a, e: calls.append((a, e)),
            authorized=lambda: valid[0])
    assert calls == [(None, None)]
    assert scene.get_entity('robot').q == [1.2]


def test_failed_rollback_is_fatal_and_never_commits_metadata():
    scene, old, edit, artifact = fixture()
    def broken(*args): raise RuntimeError('broken renderer')
    with pytest.raises(SceneRollbackError, match="scene rollback failed: broken renderer"):
        edit.replace(artifact, rebind=lambda: None, cameras=broken)
    assert set(edit.current_kwargs) == {'robot'}


def test_warmup_is_a_closed_oriented_concave_prism():
    data = warmup_mesh_bytes()
    assert validate_obj(data) == (12, 20)
    faces = [tuple(int(x)-1 for x in line.split()[1:]) for line in data.decode().splitlines() if line.startswith('f ')]
    edges = [(a, b) for face in faces for a, b in zip(face, (*face[1:], face[0]))]
    assert all(edges.count((b, a)) == 1 for a, b in edges)


@pytest.mark.parametrize("reference", ["../scene.json", "/scene.json", "sub/../scene.json", "/etc/passwd"])
def test_import_rejects_absolute_and_escaping_paths_before_reading(tmp_path, monkeypatch, reference):
    from elesim_protocol.scene_artifact import SceneArtifact

    monkeypatch.setattr(SceneArtifact, "load", lambda path: pytest.fail(f"unsafe read attempted: {path}"))
    with pytest.raises(ValueError, match="bounded relative JSON reference"):
        load_candidate(tmp_path, reference)


def test_runtime_rejects_static_arrays_selected_by_genesis_environment(monkeypatch):
    from elesim_sim.simulation.runtime_scene_edit import apply_scene_command

    monkeypatch.setitem(sys.modules, 'genesis', NS(use_ndarray=False))
    app = NS(sim_scene=NS(), cfg=NS(genesis_performance_mode=False,
        camera_execution='async_process'))
    with pytest.raises(ValueError, match='dynamic arrays'):
        apply_scene_command(NS(app=app), NS(command='clear_scene'))


@pytest.mark.parametrize("base", ["arm", "fixed_go2", "mobile_go2"])
def test_runtime_rebuild_reapplies_scene_contact_materials(monkeypatch, tmp_path, base):
    from dataclasses import dataclass

    from elesim_sim.simulation import runtime_scene_edit

    @dataclass
    class Config:
        scene_import_root: str = str(tmp_path)
        scene_manifest: str = ""
        genesis_performance_mode: bool = False
        camera_execution: str = "async_process"
        floor: bool = True
        floor_friction: float = .02
        arm_friction: float = .35
        build_dir: str = "."
        arm_urdf_name: str = "arm.urdf"
        camera_first_frame_timeout_s: float = 1.

    class Plane:
        pass

    configured = {}
    floor = NS(desc=NS(morphs=[Plane()]), links=[NS(idx=0)],
               set_friction=lambda value: configured.update(floor=value))
    robot = NS(name="robot", desc=NS(morphs=[]), links=[
        NS(name=name, set_friction=lambda value, name=name: configured.update({name: value}))
        for name in ("housing", "FL_foot")
    ])
    monkeypatch.setitem(sys.modules, "genesis", NS(use_ndarray=True, morphs=NS(Plane=Plane)))
    monkeypatch.setattr(runtime_scene_edit, "_stop_cameras", lambda scene: None)
    monkeypatch.setattr(runtime_scene_edit, "_start_cameras", lambda *args: ())

    def replace(artifact, *, rebind, cameras, commit_guard, **kwargs):
        rebind()
        entities = {}
        cameras(artifact, entities)
        with commit_guard(entities):
            return entities, 0.

    rebound = []
    scene = NS(
        scene_rebuilder=NS(replace=replace, last_timings=dict(physics_s=0., cameras_s=0.)),
        scene=NS(is_built=True, entities=[robot, floor], get_entity=lambda name: robot),
        go2=NS(_home_gait=NS(floor=None),
               rebind_entity=lambda body, arm: rebound.append((body, arm))) if base == "mobile_go2" else None,
        _camera_delivery_suspended=False,
        resume_camera_delivery=lambda: None,
        mover=NS(entity=robot, current_4dof_q=lambda: None, rebind_entity=lambda entity: None),
        go2_entity=NS(name="robot") if base != "arm" else None, sim_target_entity=None, mock_object_entities={},
        camera_render_worker=None,
    )
    app = NS(sim_scene=scene, cfg=Config(), operator_mailbox=None, imported_scene=None,
             imported_scene_entities={}, state_source=None, runtime_ready_event=None,
             markers=NS(), go2_locomotion_config=NS(mpc_physical_friction=.8))

    class Ghost:
        def __init__(self, path):
            pass

    runtime = NS(app=app, _publish_simulation_status=lambda **kwargs: None,
                 _ik_marker=NS(), _arm_ghost=Ghost("arm.urdf"))
    runtime_scene_edit.apply_scene_command(runtime, NS(command="clear_scene"))
    assert scene.floor_link_indices == (0,)
    assert scene.go2_entity is (None if base == "arm" else robot)
    if base == "mobile_go2":
        assert rebound == [(robot, robot)]
        assert scene.go2._home_gait.floor is floor
    else:
        assert not rebound
    assert configured == {"housing": .35, "FL_foot": .8, "floor": .02}


@pytest.mark.parametrize("failure", [None, "revoked", "prepare", "flush", "direct"])
def test_scene_command_releases_only_committed_frames(monkeypatch, tmp_path, failure):
    from dataclasses import dataclass
    import threading

    from elesim_sim.runtime import SimScene
    from elesim_sim.simulation import runtime_scene_edit as edit
    from elesim_sim.simulation.operator_control import SimulationOperatorMailbox

    @dataclass
    class Config:
        scene_manifest: str = ""
        scene_import_root = str(tmp_path)
        genesis_performance_mode = floor = False
        camera_execution = "async_process"
        arm_friction = floor_friction = .4
        build_dir, arm_urdf_name = ".", "arm.urdf"
        camera_first_frame_timeout_s = 1.

    physics, robot, rebuilder, artifact = fixture()
    artifact.revision = "a" * 64
    mailbox = SimulationOperatorMailbox()
    mailbox.set_session("ui", "sid")
    command = NS(command="load_scene", ui_id="ui", session_id="sid",
                 arguments={"manifest": "room.json"})
    scene = SimScene(scene=physics, scene_rebuilder=rebuilder,
                     mover=NS(entity=robot, current_4dof_q=lambda: None))
    app = NS(sim_scene=scene, cfg=Config(), operator_mailbox=mailbox, imported_scene=None,
             imported_scene_entities={}, state_source=None, runtime_ready_event=threading.Event(),
             markers=NS(), go2_locomotion_config=NS(mpc_physical_friction=.8))
    runtime = NS(app=app, _publish_simulation_status=lambda **kw: None, _ik_marker=NS(), _arm_ghost="")
    monkeypatch.setitem(sys.modules, "genesis", NS(use_ndarray=True))
    monkeypatch.setattr(edit, "load_candidate", lambda *args: artifact)
    monkeypatch.setattr(edit, "verify_scene_revision", lambda *args: None)
    monkeypatch.setattr(edit, "apply_link_friction", lambda *args, **kw: None)
    events = []

    def rebind(entity):
        # Candidate frames must be retired before rebuilding the old physics.
        assert not scene.staged_camera_streams()
        scene.mover.entity = entity
        events.append("rebind")

    def prepare(app, authorized, preparation, manifest, revision):
        assert not mailbox._lock.locked() and not app.runtime_ready_event.is_set()
        assert not app.cfg.scene_manifest and app.imported_scene is None
        tag = "new" if revision else "old"
        for name in ("hand_eye_preview", "observer"):
            scene._on_async_frame(name, tag)
        events.append("staged-" + tag)
        if revision and failure == "prepare":
            raise RuntimeError("observer not ready")
        return ("hand_eye_preview", "observer")

    guard = mailbox.scene_commit

    def commit(command):
        events.append("commit")
        if failure == "revoked":
            mailbox.set_session("other", "sid")
        return guard(command)

    def record(name, frame):
        assert not mailbox._lock.locked()
        assert (frame == "new") == ("scene_apple" in rebuilder.current_kwargs)
        assert (frame == "new") == (app.imported_scene is artifact)
        events.append((name, frame))
        if failure == "direct" and name == "observer":
            raise RuntimeError("diagnostic sink failed")

    scene.mover.rebind_entity = rebind
    monkeypatch.setattr(edit, "_start_cameras", prepare)
    monkeypatch.setattr(mailbox, "scene_commit", commit)
    scene.frame_hub = NS(publish=record, clear=lambda: None)
    scene.camera_publisher = NS(publish=lambda frame: record("dds", frame))
    scene.flush_video_frame = lambda name, **kw: failure != "flush" or name != "observer"
    if failure in {"revoked", "prepare"}:
        with pytest.raises(RuntimeError, match="previous scene restored"):
            edit.apply_scene_command(runtime, command)
        assert events.count("rebind") == 2
        assert not app.cfg.scene_manifest and not app.imported_scene_entities
        tag = "old"
    else:
        result = edit.apply_scene_command(runtime, command)
        assert result.startswith("scene ready: revision=aaaaaaaaaaaa")
        assert ("media=degraded" in result) == (failure in {"flush", "direct"})
        assert events[:3] == ["rebind", "staged-new", "commit"]
        assert app.imported_scene_entities == {"apple": physics.get_entity("scene_apple")}
        tag = "new"
    assert [event for event in events if isinstance(event, tuple)] == [
        ("rgbd", tag), ("hand_eye_preview", tag), ("dds", tag), ("observer", tag)]
    assert not mailbox.rebuilding.is_set() and app.runtime_ready_event.is_set()
    assert not scene._camera_delivery_suspended and not scene.staged_camera_streams()
