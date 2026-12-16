from __future__ import annotations

import json
import pickle
import sys
from types import ModuleType

import numpy as np
import pytest

from elesim_sim import coacd_seed


class FixtureMesh:
    def __init__(self, *, vertices, faces, process):
        assert process is False
        self.vertices = vertices
        self.faces = faces


@pytest.fixture
def seed_bundle(tmp_path, monkeypatch):
    cache_module = ModuleType("genesis.utils.cache")
    cache_root = tmp_path / "cache"
    cache_module.get_cvx_cache_dir = lambda: str(cache_root)
    trimesh_module = ModuleType("trimesh")
    trimesh_module.Trimesh = FixtureMesh
    monkeypatch.setitem(sys.modules, cache_module.__name__, cache_module)
    monkeypatch.setitem(sys.modules, trimesh_module.__name__, trimesh_module)
    monkeypatch.setattr(coacd_seed, "version", lambda name: "1.0")
    entry = "a" * 64 + "/" + "b" * 64 + ".cvx"
    seed = {
        "schema_version": 1,
        "versions": dict.fromkeys(coacd_seed.DEPENDENCIES, "1.0"),
        "entries": {
            entry: {
                "reference_dtype": "float64",
                "reference": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "mesh_scale": 2.0,
                "hulls": [{
                    "vertices": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                    "faces": [[0, 2, 1]],
                }],
            }
        },
    }
    (tmp_path / coacd_seed.SEED_NAME).write_text(json.dumps(seed))
    return tmp_path, cache_root / entry, seed, entry


def test_seed_preserves_hull_winding_and_keeps_existing_cache(seed_bundle):
    bundle, destination, seed, entry = seed_bundle
    assert coacd_seed.seed_collision_cache(bundle) == 1
    with destination.open("rb") as handle:
        reference = pickle.load(handle)
        collision = pickle.load(handle)
    expected = seed["entries"][entry]
    assert reference.dtype == np.dtype(expected["reference_dtype"])
    assert len(collision["mesh_parts"]) == len(expected["hulls"])
    np.testing.assert_array_equal(reference, expected["reference"])
    np.testing.assert_array_equal(collision["mesh_parts"][0].vertices, expected["hulls"][0]["vertices"])
    np.testing.assert_array_equal(collision["mesh_parts"][0].faces, expected["hulls"][0]["faces"])
    assert collision["mesh_scale"] == expected["mesh_scale"]

    # Regenerating an identical file would otherwise look like preservation.
    destination.write_bytes(b"existing worker result")
    before = destination.read_bytes()
    assert coacd_seed.seed_collision_cache(bundle) == 0
    assert destination.read_bytes() == before


def test_seed_skips_incompatible_library_versions(seed_bundle, monkeypatch):
    bundle, destination, _, _ = seed_bundle
    monkeypatch.setattr(coacd_seed, "version", lambda name: "2.0")
    assert coacd_seed.seed_collision_cache(bundle) == 0
    assert not destination.exists()
