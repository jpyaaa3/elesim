"""Main-thread Genesis scene edits with preserved robot state and rollback.

Mesh delivery is external. Only validated scene artifacts below the configured
Sim import root are accepted; the wire carries a relative manifest reference.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time

from elesim_protocol import SimulationCommandRequest
from elesim_protocol.environment_artifact import EnvironmentArtifact

from .scene_artifact import scene_morphs, verify_scene_revision


WARMUP_NAME = "elesim_nonconvex_warmup"
_POLYGON = ((0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2))


def warmup_mesh_bytes():
    """A closed, concave L prism. Its collision branch is shared by new OBJs."""
    vertices = [(x * .01, y * .01, z * .01) for z in (0, 1) for x, y in _POLYGON]
    cap = ((0, 1, 3), (1, 2, 3), (0, 3, 5), (3, 4, 5))
    faces = [(c, b, a) for a, b, c in cap] + [(a + 6, b + 6, c + 6) for a, b, c in cap]
    for a in range(6):
        b = (a + 1) % 6
        faces.extend(((a, b, b + 6), (a, b + 6, a + 6)))
    return ("".join("v %.5f %.5f %.5f\n" % v for v in vertices)
            + "".join("f %d %d %d\n" % (a + 1, b + 1, c + 1) for a, b, c in faces)).encode()


def add_collision_warmup(scene, genesis):
    from elesim_sim.cache import _prepare_cache_dir

    root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "elesim"
    _prepare_cache_dir(root, private=True)
    data = warmup_mesh_bytes()
    path = root / ("nonconvex-" + hashlib.sha256(data).hexdigest()[:16] + ".obj")
    if path.is_symlink():
        raise ValueError("warmup mesh must not be a symlink")
    if not path.exists():
        with path.open("xb") as handle:
            handle.write(data)
    if path.read_bytes() != data:
        raise ValueError("warmup mesh differs from the owned geometry")
    return scene.add_entity(genesis.morphs.Mesh(file=str(path), pos=(0., 0., -100.),
        fixed=True, collision=True, visualization=False, convexify=False,
        decimate=False, watertighten=None, file_meshes_are_zup=True, align=False), name=WARMUP_NAME)


def import_root(configured=""):
    root = (Path(configured).expanduser().absolute() if configured else
            Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "scene-imports")
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("scene import root must not contain symlinks")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def load_candidate(root, reference, expected_revision=""):
    args = SimulationCommandRequest._arguments("load_scene", {
        "manifest": reference, "expected_revision": expected_revision})
    artifact = verify_scene_revision(Path(root) / args["manifest"])
    if isinstance(artifact, EnvironmentArtifact) and not expected_revision:
        raise ValueError("runtime environment import requires an expected revision")
    if expected_revision and artifact.revision != expected_revision:
        raise ValueError("scene artifact revision differs from the requested revision")
    return artifact


def entity_kwargs(entity):
    desc = entity.desc
    return dict(morph=desc.morphs[0] if len(desc.morphs) == 1 else tuple(desc.morphs),
        material=desc.material, surface=desc.surface, visualize_contact=desc.visualize_contact)


def _copy(value):
    return value.clone() if hasattr(value, "clone") else value.copy()


@dataclass
class EntityState:
    qpos: object
    velocity: object
    properties: dict
    position: object
    quaternion: object

    @classmethod
    def read(cls, entity):
        properties = {}
        if int(entity.n_dofs):
            for name in ("kp", "kv", "damping", "armature", "frictionloss"):
                properties[name] = _copy(getattr(entity, "get_dofs_" + name)())
        return cls(_copy(entity.get_qpos()), _copy(entity.get_dofs_velocity()), properties,
            _copy(entity.get_pos()), _copy(entity.get_quat()))

    def restore(self, entity):
        for name, value in self.properties.items():
            getattr(entity, "set_dofs_" + name)(value)
        if len(self.qpos):
            entity.set_qpos(self.qpos)
        # Fixed roots, including articulated fixed-base arms, have no root
        # pose in qpos. A set_pos/set_quat after startup must survive edits.
        for name, value in (('pos',self.position), ('quat',self.quaternion)):
            equal = getattr(entity,'get_'+name)() == value
            if not bool(equal.all() if hasattr(equal,'all') else equal):
                getattr(entity,'set_'+name)(value)
        if len(self.velocity):
            entity.set_dofs_velocity(self.velocity)


class SceneRollbackError(RuntimeError):
    """A failed rollback leaves no valid physics state to resume."""


class SceneRebuilder:
    def __init__(self, scene, genesis, imported_entities=None, *, editor_factory=None,
                 floor_enabled=False):
        if editor_factory is None:
            from genesis.engine.interactive_scene import InteractiveScene

            editor_factory = InteractiveScene

        self.scene, self.genesis = scene, genesis
        self.editor = editor_factory(scene)
        imported = {id(value) for value in (imported_entities or {}).values()}
        self.current_kwargs = {entity.name: entity_kwargs(entity) for entity in scene.entities}
        self.base_kwargs = {e.name: self.current_kwargs[e.name] for e in scene.entities
                            if id(e) not in imported}
        self.floor_name = None
        if floor_enabled:
            self.floor_name = next((name for name, options in self.base_kwargs.items()
                                    if isinstance(options["morph"], genesis.morphs.Plane)), None)
            if self.floor_name is None:
                # Cold startup inside an environment skipped the Plane. Keep
                # its recipe for clear_scene and subsequent object-only scenes.
                self.floor_name = "elesim_default_floor"
                self.base_kwargs = {self.floor_name: dict(morph=genesis.morphs.Plane()),
                                    **self.base_kwargs}
        self.last_timings = {}

    @property
    def base_names(self):
        return tuple(name for name in self.base_kwargs if name in self.current_kwargs)

    def desired(self, artifact):
        desired = self.base_kwargs.copy()
        if isinstance(artifact, EnvironmentArtifact) and self.floor_name is not None:
            del desired[self.floor_name]
        names = {}
        for key, morph in scene_morphs(self.genesis, artifact) if artifact is not None else ():
            name = "scene_" + key
            if name in desired:
                raise ValueError("scene object name conflicts with a runtime entity")
            names[key] = name
            desired[name] = dict(morph=morph)
        return desired, names

    def replace(self, artifact, *, rebind, cameras, authorized=lambda: True, validate=lambda: None,
                commit_guard=nullcontext, before_rollback=lambda: None):
        """Prepare cameras privately. Only the caller may publish after this returns."""
        desired, names = self.desired(artifact)
        old = self.current_kwargs
        state = {entity.name: EntityState.read(entity) for entity in self.scene.entities}
        if not authorized():
            raise PermissionError("simulation session changed before scene rebuild")

        def build(kwargs):
            self.editor.rebuild(entities_kwargs=kwargs)
            self.scene.step()
            if self.editor._rebuild_pending or not self.scene.is_built:
                raise RuntimeError("Genesis did not apply the pending scene rebuild")
            for entity in self.scene.entities:
                if entity.name in state:
                    state[entity.name].restore(entity)
            rebind()
            # Rebinding must not overwrite the saved qpos/velocity or gains.
            for entity in self.scene.entities:
                if entity.name in state:
                    state[entity.name].restore(entity)

        started = time.monotonic()
        self.last_timings = {}
        try:
            build(desired)
            self.last_timings['physics_s'] = time.monotonic() - started
            validate()
            if not authorized():
                raise PermissionError("simulation session changed during scene rebuild")
            entities = {key: self.scene.get_entity(name) for key, name in names.items()}
            camera_started = time.monotonic()
            cameras(artifact, entities)
            self.last_timings['cameras_s'] = time.monotonic() - camera_started
            if not authorized():
                raise PermissionError("simulation session changed before scene activation")
            with commit_guard(entities):
                self.current_kwargs = desired
        except Exception as error:
            try:
                self.current_kwargs = old
                before_rollback()
                build(old)
                cameras(None, None)  # Restore the previously committed camera revision.
            except Exception as rollback_error:
                raise SceneRollbackError(f"scene rollback failed: {rollback_error}") from error
            raise RuntimeError(f"scene rebuild failed; previous scene restored: {error}") from error
        return entities, time.monotonic() - started
