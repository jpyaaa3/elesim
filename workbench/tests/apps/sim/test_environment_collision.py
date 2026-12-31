from collections import Counter
import hashlib
from types import SimpleNamespace as NS

import pytest

from elesim_sim.simulation.environment_collision import MAX_SHELLS, collision_mesh, verify_collision_grids


def _shells(count):
    """Interleaved caps and sides of independent triangular prisms."""
    vertices = [(0, 0, 1), (1, 0, 1), (0, 1, 1), (0, 0, .99), (1, 0, .99), (0, 1, .99)]
    faces = [(1, 2, 3), (6, 5, 4), (2, 1, 4), (2, 4, 5), (3, 2, 5), (3, 5, 6), (1, 3, 6), (1, 6, 4)]
    rows = [f"v {x+i} {y} {z}" for i in range(count) for x, y, z in vertices]
    rows.extend(f"f {a+6*i} {b+6*i} {c+6*i}" for a, b, c in faces for i in range(count))
    return ("\n".join(rows) + "\n").encode()


def test_split_preserves_every_vertex_face_and_edge_even_for_touching_shells(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "source.obj"
    source.write_bytes(_shells(1))
    assert collision_mesh(source) == source
    data = _shells(3)
    source.write_bytes(data)
    output = collision_mesh(source)
    assert output != source and source.read_bytes() == data
    assert collision_mesh(source) == output
    result = output.read_bytes()
    assert output.stem == hashlib.sha256(result).hexdigest()
    records = result.splitlines()
    assert Counter(r for r in records if not r.startswith(b"o ")) == Counter(data.splitlines())
    assert [r for r in records if r.startswith(b"o ")] == [b"o shell_0", b"o shell_1", b"o shell_2"]
    for i, record in enumerate(result.split(b"o ")[1:]):
        triangles = record.splitlines()[1:]
        assert len(triangles) == 8
        assert all(6*i < int(v) <= 6*(i+1) for row in triangles for v in row.split()[1:])


def test_cache_tamper_and_symlink_fail_before_mesh_import(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "source.obj"
    source.write_bytes(_shells(2))
    path = collision_mesh(source)
    path.write_bytes(b"mtllib should-never-load.mtl\n")
    with pytest.raises(ValueError, match="cached"):
        collision_mesh(source)
    path.rename(tmp_path / "corrupt.obj")
    path.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        collision_mesh(source)


def test_built_geometry_count_must_match_the_source_components(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "source.obj"
    source.write_bytes(_shells(1))
    entity = NS(desc=NS(morphs=[NS(file=str(source))]), geoms=[object()])
    verify_collision_grids(source, entity)
    source.write_bytes(_shells(2))
    path = collision_mesh(source)
    entity.desc.morphs[0].file = str(path)
    with pytest.raises(RuntimeError, match="1 collision geoms for 2"):
        verify_collision_grids(source, entity)
    entity.geoms.append(object())
    verify_collision_grids(source, entity)
    path.write_bytes(b"o shell_0\n")
    with pytest.raises(ValueError, match="changed during build"):
        verify_collision_grids(source, entity)


def test_refuse_excessive_sdf_grid_allocation_before_creating_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "source.obj"
    source.write_bytes(_shells(MAX_SHELLS + 1))
    with pytest.raises(ValueError, match="independent collision shells"):
        collision_mesh(source)
    assert not (tmp_path / "cache").exists()
