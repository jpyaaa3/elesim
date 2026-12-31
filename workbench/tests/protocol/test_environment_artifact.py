"""Environment parsing is independent of Pilot, Sim and image codecs."""
import hashlib
import json
import struct
import zlib

import pytest

from elesim_protocol.environment_artifact import (
    EnvironmentArtifact, FILES, INSPECTION_FILES, INSPECTION_SCHEMA, MATERIAL,
)


IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
FRONT = b"v 0 0 1\nv 1 0 1\nv 0 1 1\n"
VISUAL = (b"mtllib environment.mtl\n" + FRONT + b"vt 0 0\nvt 1 0\nvt 0 1\n"
          b"usemtl environment\nf 1/1 2/2 3/3\n")
COLLISION = (FRONT + b"v 0 0 0.99\nv 1 0 0.99\nv 0 1 0.99\n"
             b"f 1 2 3\nf 6 5 4\nf 2 1 4\nf 2 4 5\nf 3 2 5\nf 3 5 6\nf 1 3 6\nf 1 6 4\n")


def _png(width=1, pixels=bytes(4)):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))

    header = struct.pack(">IIBBBBB", width, 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def fixture(root, *, inspection=False, **changes):
    trajectory = dict(world_from_body=[IDENTITY], world_from_camera=None, timestamps=None)
    payloads = dict(visual=VISUAL, material=MATERIAL, atlas=_png(), collision=COLLISION,
                    observed=bytes([1]), trajectory=json.dumps(trajectory).encode())
    raw = dict(schema_version=2, scene_id="room", frame_id="world", units="m", axes="Z-up",
               files={}, world_from_map=IDENTITY, alignment="measured", map_revision=1,
               sensor="lidar", calibration_id="abc", collision_thickness_m=.01)
    if inspection:
        raw.update(schema_version=3, inspection=dict(
            mode="rgbd", sensor_digest="1"*64, report_sha256="2"*64,
            estimate_sha256="3"*64, rays_sha256="4"*64))
        payloads.update(inspection_visual=VISUAL.replace(FRONT, FRONT.replace(b" 1\n", b" 1.1\n")),
                        inspection_material=MATERIAL, inspection_atlas=_png(),
                        inspection_observed=bytes([1]))
    payloads.update(changes)
    roles = FILES | INSPECTION_FILES
    for role, data in payloads.items():
        name = roles[role][0]
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        raw["files"][role] = dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest = root / "scene.json"
    manifest.write_text(json.dumps(raw))
    return manifest


def test_immutable_revision_binds_all_files(tmp_path):
    manifest = fixture(tmp_path)
    env = EnvironmentArtifact.load(manifest)
    assert env.revision == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert env.visual_file == tmp_path / "visual/environment.obj"
    assert env.inspection_file is None
    for role, (name, _) in FILES.items():
        path = tmp_path / name
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with pytest.raises(ValueError, match=role):
            EnvironmentArtifact.load(manifest)
        path.write_bytes(data)


@pytest.mark.parametrize("changes", [
    {"visual": VISUAL.replace(b"vt 0 1", b"vt 0 inf")},
    {"visual": VISUAL.replace(b"vt 0 1", b"vt 0 1.1")},
    {"visual": VISUAL.replace(b"vt 0 1", b"vt 0 0")},
    {"visual": VISUAL.replace(b"3/3", b"3/4")},
    {"visual": VISUAL.replace(b"3/3", b"4/3")},
    {"visual": VISUAL.replace(b"environment.mtl", b"../outside.mtl")},
    {"material": MATERIAL.replace(b"atlas_000.png", b"../foreign.tif")},
    {"observed": bytes([2])},
    {"collision": COLLISION[:-8]},
    {"collision": COLLISION.replace(b"0.99", b"1.01")},
    {"collision": COLLISION.replace(b"v 1 ", b"v 2 ")},
    {"atlas": _png(width=50_000)},
    {"atlas": _png(pixels=bytes(10_000))},
    {"atlas": _png() + b"trailing"},
    {"atlas": _png(pixels=bytes([5, 0, 0, 0]))},
])
def test_invalid_authenticated_payloads_are_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        EnvironmentArtifact.load(fixture(tmp_path, **changes))


def test_path_escape_symlink_and_incompatible_frame(tmp_path):
    manifest = fixture(tmp_path)
    with pytest.raises(ValueError, match="frame"):
        EnvironmentArtifact.load(manifest, expected_frame="camera")
    raw = json.loads(manifest.read_text())
    raw["files"]["visual"]["path"] = "../visual/environment.obj"
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="reference"):
        EnvironmentArtifact.load(manifest)
    manifest = fixture(tmp_path)
    directory = tmp_path / "visual"
    directory.rename(tmp_path / "elsewhere")
    directory.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        EnvironmentArtifact.load(manifest)


@pytest.mark.parametrize("mode", ["rgbd", "stereo"])
def test_inspection_keeps_base_geometry_and_binds_each_visual_file(tmp_path, mode):
    base = json.loads(fixture(tmp_path).read_text())
    manifest = fixture(tmp_path, inspection=True)
    raw = json.loads(manifest.read_text())
    raw["inspection"]["mode"] = mode
    manifest.write_text(json.dumps(raw))
    env = EnvironmentArtifact.load(manifest)
    assert INSPECTION_SCHEMA == 3 and env.sensor == "lidar"
    assert env.revision == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert env.inspection_file == tmp_path / "inspection/environment.obj"
    assert env.inspection_file.read_bytes() != env.visual_file.read_bytes()
    assert env.collision_file.read_bytes() == COLLISION
    assert {key: raw["files"][key] for key in FILES} == base["files"]
    for role, (name, _) in INSPECTION_FILES.items():
        path = tmp_path / name
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with pytest.raises(ValueError, match=role):
            EnvironmentArtifact.load(manifest)
        path.write_bytes(data)


@pytest.mark.parametrize("change", [
    lambda x: x.update(schema_version=2),
    lambda x: x.update(schema_version=3.0),
    lambda x: x.update(schema_version=4),
    lambda x: x.update(sensor="rgbd"),
    lambda x: x.update(sensor="stereo"),
    lambda x: x.update(frame_id="camera"),
    lambda x: x.pop("inspection"),
    lambda x: x["inspection"].update(mode="photos"),
    lambda x: x["inspection"].update(collision=True),
    lambda x: x["inspection"].pop("rays_sha256"),
    lambda x: x["inspection"].update(estimate_sha256="a"*63),
    lambda x: x["inspection"].update(report_sha256="A"*64),
    lambda x: x["inspection"].update(sensor_digest=None),
    lambda x: x["files"].pop("inspection_observed"),
    lambda x: x["files"].pop("collision"),
    lambda x: x["files"].update(inspection_collision=x["files"]["collision"]),
    lambda x: x["files"]["inspection_atlas"].update(path="visual/atlas_000.png"),
    lambda x: x["files"]["inspection_material"].update(bytes=True),
])
def test_inspection_rejects_schema_provenance_and_role_mismatch(tmp_path, change):
    manifest = fixture(tmp_path, inspection=True)
    raw = json.loads(manifest.read_text())
    change(raw)
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        EnvironmentArtifact.load(manifest)


def test_schema_two_never_imports_inspection_files(tmp_path):
    previous = json.loads(fixture(tmp_path, inspection=True).read_text())
    manifest = fixture(tmp_path)
    assert EnvironmentArtifact.load(manifest).inspection_file is None
    raw = json.loads(manifest.read_text())
    for extra in ({"inspection": previous["inspection"]}, {"files": previous["files"]},
                  {"schema_version": 3}):
        manifest.write_text(json.dumps(raw | extra))
        with pytest.raises(ValueError):
            EnvironmentArtifact.load(manifest)


@pytest.mark.parametrize("changes", [
    {"inspection_visual": VISUAL.replace(b"v 1 0 1", b"v 101 0 1")},
    {"inspection_visual": VISUAL.replace(b"vt 1 0", b"vt 1.1 0")},
    {"inspection_visual": VISUAL.replace(b"environment.mtl", b"../visual/environment.mtl")},
    {"inspection_material": MATERIAL.replace(b"atlas_000.png", b"../atlas0.png")},
    {"inspection_atlas": _png(width=4097)},
    {"inspection_atlas": _png(pixels=bytes(200))},
    {"inspection_observed": bytes([1, 0])},
    {"inspection_observed": bytes([2])},
    {"collision": COLLISION.replace(b"v 1 ", b"v 2 ")},
])
def test_inspection_rechecks_authenticated_content_and_base_shell(tmp_path, changes):
    with pytest.raises(ValueError):
        EnvironmentArtifact.load(fixture(tmp_path, inspection=True, **changes))


def test_inspection_rejects_symlink_and_oversized_slot(tmp_path):
    manifest = fixture(tmp_path, inspection=True)
    (tmp_path / "inspection/observed.u8").write_bytes(bytes(INSPECTION_FILES["inspection_observed"][1]+1))
    with pytest.raises(ValueError, match="byte budget"):
        EnvironmentArtifact.load(manifest)
    fixture(tmp_path, inspection=True)
    folder = tmp_path / "inspection"
    folder.rename(tmp_path / "external")
    folder.symlink_to(tmp_path / "external", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        EnvironmentArtifact.load(manifest)
