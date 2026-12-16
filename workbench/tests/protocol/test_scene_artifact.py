import hashlib
import json

import pytest

from elesim_protocol.scene_artifact import SceneArtifact, validate_obj


TRIANGLE = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


def artifact(tmp_path):
    mesh = tmp_path / "apple-1.obj"
    mesh.write_bytes(TRIANGLE)
    raw = {"schema_version": 1, "scene_id": "orchard", "frame_id": "world", "units": "m",
        "objects": [{"object_id": "apple-1", "label": "apple", "role": "target",
            "mesh_file": mesh.name, "sha256": hashlib.sha256(TRIANGLE).hexdigest(),
            "observed_points": 30, "predicted_points": 40}], "provenance": {}}
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(raw))
    return path, raw


def test_scene_artifact_verifies_revision_and_geometry(tmp_path):
    path, _ = artifact(tmp_path)
    scene = SceneArtifact.load(path)
    assert scene.revision == hashlib.sha256(path.read_bytes()).hexdigest()
    assert scene.objects[0].mesh_file == tmp_path / "apple-1.obj"
    (tmp_path / "apple-1.obj").write_bytes(TRIANGLE + b"# modified\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        SceneArtifact.load(path)


@pytest.mark.parametrize("field,value,reason", [
    ("units", "mm", "frame/units"),
    ("frame_id", "camera", "frame/units"),
    ("schema_version", True, "artifact schema"),
    ("schema_version", 2, "artifact schema"),
])
def test_incompatible_frame_units_or_schema_fail(tmp_path, field, value, reason):
    path, raw = artifact(tmp_path)
    raw[field] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=reason):
        SceneArtifact.load(path)


@pytest.mark.parametrize("field,value,reason", [
    ("mesh_file", "../apple-1.obj", "mesh file must match"),
    ("object_id", "../apple-1", "invalid scene identifier"),
    ("observed_points", 0, "point counts"),
    ("predicted_points", True, "point counts"),
    ("role", "fruit", "invalid scene object role"),
    ("sha256", "wrong", "mesh digest mismatch"),
])
def test_invalid_object_contract_fails(tmp_path, field, value, reason):
    path, raw = artifact(tmp_path)
    raw["objects"][0][field] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=reason):
        SceneArtifact.load(path)


def test_manifest_rejects_nonfinite_metadata(tmp_path):
    path, raw = artifact(tmp_path)
    raw["provenance"] = {"quality": float("nan")}
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="non-finite"):
        SceneArtifact.load(path)


def test_manifest_and_mesh_reject_symlinks(tmp_path):
    path, _ = artifact(tmp_path)
    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        SceneArtifact.load(linked / "scene.json")
    mesh = tmp_path / "apple-1.obj"
    mesh.unlink()
    other = tmp_path / "other.obj"
    other.write_bytes(TRIANGLE)
    mesh.symlink_to(other)
    with pytest.raises(ValueError, match="symlink"):
        SceneArtifact.load(path)


@pytest.mark.parametrize("data,reason", [
    pytest.param(b"v nan 0 0\n" + TRIANGLE, "coordinates must be finite", id="nonfinite"),
    pytest.param(b"mtllib external.mtl\n" + TRIANGLE, "only vertices", id="external-file"),
    pytest.param(TRIANGLE.replace(b"1 2 3", b"1 2 4"), "face index outside", id="missing-vertex"),
    pytest.param(TRIANGLE.replace(b"0 1 0", b"2 0 0"), "degenerate", id="collinear"),
    pytest.param(TRIANGLE.replace(b"1 2 3", b"-1 -2 -3"), "invalid triangular face", id="negative"),
])
def test_obj_accepts_only_bounded_finite_triangular_geometry(data, reason):
    with pytest.raises(ValueError, match=reason):
        validate_obj(data)
