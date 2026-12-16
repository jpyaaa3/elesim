"""Install model-bundled collision hull arrays into the local Genesis cache."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import pickle
import re
import tempfile

from elesim_sim.cache import _prepare_cache_dir


SEED_NAME = "coacd-seed.json"
DEPENDENCIES = ("genesis-world", "coacd", "numpy", "trimesh")


def seed_collision_cache(bundle: Path) -> int:
    """Reuse hulls for this exact cache format without loading bundled pickle."""
    source = bundle / SEED_NAME
    if not source.is_file():
        return 0

    seed = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(seed, dict) or seed.get("schema_version") != 1:
        raise ValueError("invalid CoACD seed schema")
    try:
        versions = {name: version(name) for name in DEPENDENCIES}
    except PackageNotFoundError:
        return 0
    if seed.get("versions") != versions:
        print("[sim-cache] bundled CoACD seed requires different library versions", flush=True)
        return 0

    import numpy as np
    from genesis.utils.cache import get_cvx_cache_dir
    from trimesh import Trimesh

    records = seed.get("entries")
    if not isinstance(records, dict) or not records:
        raise ValueError("CoACD seed has no entries")
    root = Path(get_cvx_cache_dir())
    installed = 0
    for name, record in records.items():
        if not re.fullmatch(r"[0-9a-f]{64}/[0-9a-f]{64}\.cvx", name):
            raise ValueError(f"invalid CoACD seed entry path: {name!r}")
        destination = root / name
        if os.path.lexists(destination):
            continue
        dtype = record["reference_dtype"]
        if dtype not in {"float32", "float64"}:
            raise ValueError("invalid CoACD reference dtype")
        reference = np.asarray(record["reference"], dtype=dtype)
        scale = float(record["mesh_scale"])
        if (
            reference.ndim != 2 or reference.shape[1] != 3
            or len(reference) == 0 or not np.isfinite(reference).all()
            or not math.isfinite(scale) or scale <= 0
        ):
            raise ValueError("invalid CoACD reference mesh")
        hulls = []
        for hull in record["hulls"]:
            vertices = np.asarray(hull["vertices"], dtype=np.float64)
            faces = np.asarray(hull["faces"])
            if (
                vertices.ndim != 2 or vertices.shape[1] != 3
                or not np.isfinite(vertices).all()
                or faces.ndim != 2 or faces.shape[1] != 3
                or faces.dtype.kind not in "iu" or not len(faces)
                or faces.min() < 0 or faces.max() >= len(vertices)
            ):
                raise ValueError("invalid CoACD collision hull")
            hulls.append(Trimesh(vertices=vertices, faces=faces, process=False))
        if not hulls:
            raise ValueError("CoACD seed entry has no hulls")
        payload = {"mesh_parts": hulls, "mesh_scale": scale}
        _prepare_cache_dir(destination.parent, private=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent) as staged:
            pickle.dump(reference, staged, protocol=pickle.HIGHEST_PROTOCOL)
            pickle.dump(payload, staged, protocol=pickle.HIGHEST_PROTOCOL)
            staged.flush()
            # Genesis reads two independent pickle records. Publish both
            # together and avoid replacing a result written by another worker.
            try:
                os.link(staged.name, destination)
            except FileExistsError:
                continue
        installed += 1
    return installed
