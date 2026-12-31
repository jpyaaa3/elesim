"""Import the same verified scene into physics and camera replicas at build."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from elesim_protocol.environment_artifact import (
    ENVIRONMENT_SCHEMA, INSPECTION_SCHEMA, EnvironmentArtifact,
)
from elesim_protocol.scene_artifact import SCENE_ARTIFACT_SCHEMA, SceneArtifact, regular_file


def _scene_header(manifest):
    # Use the original manifest budget and symlink policy even for dispatch.
    # Each schema owns full validation. A bad environment must never fall back
    # to the untextured object loader.
    path = Path(manifest).expanduser().absolute()
    data = regular_file(path, 256 << 10)
    try:
        raw = json.loads(data)
    except RecursionError as exc:
        raise ValueError("invalid scene manifest nesting") from exc
    version = raw.get("schema_version") if isinstance(raw, dict) else None
    loaders = {SCENE_ARTIFACT_SCHEMA: SceneArtifact, ENVIRONMENT_SCHEMA: EnvironmentArtifact,
               INSPECTION_SCHEMA: EnvironmentArtifact}
    if type(version) is not int or version not in loaders:
        raise ValueError("unsupported scene artifact schema")
    return path, loaders[version], hashlib.sha256(data).hexdigest()


def scene_floor_recipe(configured, manifest, *, replica_revision=None):
    """Decide whether to build the default Plane and pin that decision.

    A reconstructed environment owns its own ground, including holes. The
    physics and render builders pass this same revision to the full loader.
    """
    if not manifest:
        return bool(configured), ""
    _, loader, revision = _scene_header(manifest)
    if replica_revision is not None:
        if loader is EnvironmentArtifact and not replica_revision:
            raise ValueError("environment replica requires the physics scene revision")
        if replica_revision and replica_revision != revision:
            raise ValueError("scene artifact revision differs from the physics scene")
    return bool(configured) and loader is not EnvironmentArtifact, revision


def bind_floor(scene, genesis, *, enabled, friction):
    """Bind contact readers to the newly built physics handles, also on rollback."""
    scene.floor_link_indices = ()
    if not enabled:
        return None
    support = next((e for e in scene.scene.entities
                    if any(isinstance(m, genesis.morphs.Plane) for m in e.desc.morphs)), None)
    if support is not None:
        # The arm's automatic floor-release test accepts any contact on these
        # links. The environment's single link also contains walls and ceilings.
        scene.floor_link_indices = tuple(link.idx for link in support.links)
    else:
        support = scene.scene.get_entity("scene_environment_collision")
    support.set_friction(float(friction))
    gait = getattr(scene.go2, "_home_gait", None)
    if gait:
        gait.floor = support
    return support


def verify_built_environment(artifact, entities):
    if isinstance(artifact, EnvironmentArtifact):
        from .environment_collision import verify_collision_grids

        verify_collision_grids(artifact.collision_file, entities["environment_collision"])


def verify_scene_revision(manifest, expected_revision=""):
    path, loader, revision = _scene_header(manifest)
    artifact = loader.load(path, expected_frame="world")
    if artifact.revision != revision:
        raise ValueError("scene artifact changed during validation")
    if expected_revision and artifact.revision != expected_revision:
        raise ValueError("scene artifact revision differs from the physics scene")
    return artifact


def scene_morphs(genesis, artifact, *, collision=True):
    # Vertices are already in world axes/metres. The recorded world_from_map
    # describes the export operation and must not be applied again.
    def mesh(path, **options):
        return genesis.morphs.Mesh(file=str(path), pos=(0., 0., 0.), scale=1.,
            fixed=True, file_meshes_are_zup=True, align=False, decimate=False,
            convexify=False, watertighten=None, **options)

    if isinstance(artifact, EnvironmentArtifact):
        yield "environment_visual", mesh(artifact.visual_file, visualization=True, collision=False)
        if collision:
            from .environment_collision import collision_mesh

            yield "environment_collision", mesh(collision_mesh(artifact.collision_file),
                visualization=False, collision=True, group_by_material=False,
                merge_submeshes_for_collision=False)
        if artifact.inspection_file is not None:
            # Wrist-only detail is visible in both replicas and the viewer.
            # Contact and virtual LiDAR still use the original environment.
            yield "environment_inspection", mesh(artifact.inspection_file,
                visualization=True, collision=False)
    else:
        for obj in artifact.objects:
            yield obj.object_id, mesh(obj.mesh_file, collision=bool(collision))


def add_scene_artifact(scene, genesis, manifest, *, collision=True, expected_revision=""):
    artifact = verify_scene_revision(manifest, expected_revision)
    environment = isinstance(artifact, EnvironmentArtifact)
    if environment and not collision and not expected_revision:
        raise ValueError("environment replica requires the physics scene revision")
    entities = {}
    for key, morph in scene_morphs(genesis, artifact, collision=collision):
        # Environment meshes share a file stem. Explicit, distinct names
        # keep the handles stable when InteractiveScene rebuilds or rolls back.
        names = {"name": "scene_" + key} if environment else {}
        entities[key] = scene.add_entity(morph, **names)
    # Genesis may read files while constructing entities. Fail before readiness
    # if a producer replaced a supposedly immutable bundle during that work.
    verify_scene_revision(manifest, artifact.revision)
    return artifact, entities
