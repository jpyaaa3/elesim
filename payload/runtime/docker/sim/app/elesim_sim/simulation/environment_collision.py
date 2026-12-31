"""Give independent measured shells independent Genesis distance grids."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from elesim_protocol.environment_artifact import MAX_COLLISION_SHELLS as MAX_SHELLS
from elesim_protocol.scene_artifact import MAX_MESH_BYTES, regular_file, validate_obj
from elesim_sim.cache import _prepare_cache_dir


def _split_shells(data):
    """Regroup complete triangle records without changing a single edge.

    Shared vertex indices define a connected shell. In particular we must
    not weld a thin wall to a floor that touches it.
    """
    nv, nf = validate_obj(data)
    vertices, faces = [], []
    for line in data.splitlines():
        if line.startswith(b"v "):
            vertices.append(line)
        elif line.startswith(b"f "):
            faces.append(line)
        else:
            raise ValueError("invalid environment collision record")
    if len(vertices) != nv or len(faces) != nf:
        raise ValueError("invalid environment collision geometry")
    indices = np.asarray([line.split()[1:] for line in faces], dtype=np.int64) - 1
    a, b = indices.ravel(), indices[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(a.size, bool), (a, b)), shape=(nv, nv))
    _, labels = connected_components(graph, directed=False)
    groups = {}
    for index, face in zip(indices[:, 0], faces):
        groups.setdefault(labels[index], []).append(face)
    if len(groups) > MAX_SHELLS:
        raise ValueError(f"environment exceeds {MAX_SHELLS} independent collision shells")
    if len(groups) == 1:
        return None
    # Give Genesis a separate submesh per connected component.
    lines = vertices
    for i, group in enumerate(groups.values()):
        lines.append(f"o shell_{i}".encode("ascii"))
        lines.extend(group)
    return b"\n".join(lines) + b"\n"


def collision_mesh(source: Path) -> Path:
    """Keep the verified source bundle immutable and never follow cache links."""
    data = _split_shells(regular_file(source, MAX_MESH_BYTES))
    if data is None:
        return source
    root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "elesim" / "shells"
    _prepare_cache_dir(root, private=True)
    path = root / (hashlib.sha256(data).hexdigest() + ".obj")
    if not os.path.lexists(path):
        # Sim instances may share a cache. A reader must only see complete
        # files. A conflicting existing file is checked, never overwritten.
        with tempfile.NamedTemporaryFile(dir=root) as pending:
            pending.write(data)
            pending.flush()
            try:
                os.link(pending.name, path)
            except FileExistsError:
                pass
    if regular_file(path, len(data)) != data:
        raise ValueError("cached environment collision mesh differs from verified geometry")
    return path


def verify_collision_grids(source: Path, entity) -> None:
    """Reject a loader that silently combined the shells into one coarse grid."""
    path = Path(entity.desc.morphs[0].file)
    expected = 1
    if path != source:
        data = regular_file(path, MAX_MESH_BYTES + 32 * MAX_SHELLS)
        if hashlib.sha256(data).hexdigest() != path.stem:
            raise ValueError("cached environment collision mesh changed during build")
        expected = data.count(b"\no shell_")
    actual = len(entity.geoms)
    if not expected or expected != actual:
        raise RuntimeError(f"Genesis built {actual} collision geoms for {expected} environment shells")
