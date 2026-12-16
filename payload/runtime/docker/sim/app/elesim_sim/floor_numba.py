"""Prepare Genesis Numba specializations used by the floor, visualizer and rigid solver."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import tempfile

_FLOOR_SIGNATURES = {"_np_z_up_to_R": 1, "_np_transform_by_quat": 1, "_np_quat_mul": 1}
_VISUALIZER_SIGNATURES = {"_np_z_up_to_R": 2, "_np_quat_to_R": 1}
_SOLVER_SIGNATURES = {"_np_quat_to_xyz": 1, "_np_quat_to_R": 2, "_np_transform_by_quat": 2}
SEED_PATH = Path("/opt/elesim/sim-floor-numba")


def _cache_groups(root: Path, *, require_solver: bool = False) -> list[tuple[Path, ...]]:
    signatures = dict(_FLOOR_SIGNATURES)
    has_solver = require_solver or any(root.glob("*/geom._np_quat_to_xyz-*.nbi"))
    if has_solver or any(root.glob("*/geom._np_quat_to_R-*.nbi")):
        signatures.update(_VISUALIZER_SIGNATURES)
    if has_solver:
        signatures.update(_SOLVER_SIGNATURES)
    groups = []
    for name, count in signatures.items():
        indexes = list(root.glob(f"*/geom.{name}-*.nbi"))
        if len(indexes) != 1:
            raise ValueError(f"expected one Numba index for {name}")
        index = indexes[0]
        if not re.fullmatch(r"utils_[0-9a-f]+", index.parent.name) or not re.fullmatch(
            rf"geom\.{name}-[0-9]+\.py[0-9]+\.nbi", index.name
        ):
            raise ValueError(f"unexpected Genesis Numba cache path: {index}")
        if index.parent.is_symlink() or not index.parent.is_dir():
            raise ValueError(f"unsafe Genesis Numba cache bucket: {index.parent}")
        binaries = tuple(index.with_suffix(f".{slot}.nbc") for slot in range(1, count + 1))
        group = (*binaries, index)
        if any(path.is_symlink() or not path.is_file() for path in group):
            raise ValueError(f"incomplete Numba cache for {name}")
        groups.append(tuple(path.relative_to(root) for path in group))
    return groups


def precompile(destination: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="elesim-floor-numba-") as scratch:
        root = Path(scratch)
        os.environ["NUMBA_CACHE_DIR"] = scratch

        import genesis as gs
        from genesis.utils import geom
        import numpy as np
        from numba import types

        gs.init(backend=gs.cpu, precision="32", logging_level="warning")
        try:
            normal = np.array((0, 0, 1), dtype=np.float32)
            quat32 = np.array((1, 0, 0, 0), dtype=np.float32)
            quat64 = quat32.astype(np.float64)
            # These dtypes and explicit None arguments match Plane.add_entity.
            geom._np_z_up_to_R(normal, None, None)
            geom._np_transform_by_quat(normal, quat64, None)
            geom._np_quat_mul(quat64, quat32, None)
            # The visualizer writes rotation matrices into slices of 4x4
            # transforms. Numba distinguishes these strided outputs from None.
            light_pose = np.empty((4, 4), dtype=np.float32)
            geom._np_z_up_to_R(normal, None, light_pose[:3, :3])
            quaternions = np.broadcast_to(quat32, (1, 2, 4)).copy()
            mesh_poses = np.empty((1, 2, 4, 4), dtype=np.float32)
            geom._np_quat_to_R(quaternions, mesh_poses[..., :3, :3])
            # Kinematics omits the output argument for Euler angles. Explicit
            # None would compile a different specialization. Collision transforms
            # combine float32 points with float64 quaternions.
            geom._np_quat_to_xyz.compile((
                types.Array(types.float32, 2, "C"), types.boolean, types.Omitted(None),
            ))
            geom._np_quat_to_R.compile((types.Array(types.float64, 1, "C"), types.none))
            geom._np_transform_by_quat.compile((
                types.Array(types.float32, 3, "C"), types.Array(types.float64, 3, "C"), types.none,
            ))
            for group in _cache_groups(root, require_solver=True):
                for relative in group:
                    path = destination / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(root / relative, path)
        finally:
            gs.destroy()


def install_seed(source: Path, destination: Path) -> int:
    if not source.is_dir():
        return 0
    from elesim_sim.cache import _prepare_cache_dir

    installed = 0
    for group in _cache_groups(source):
        if any(os.path.lexists(destination / relative) for relative in group):
            continue
        parent = (destination / group[-1]).parent
        _prepare_cache_dir(parent, private=True)
        # Publish the index last. An existing index and its binaries belong
        # together, even when only one of the bundled signatures is present.
        published = []
        try:
            for relative in group:
                target = destination / relative
                with tempfile.NamedTemporaryFile(dir=parent) as stage:
                    with (source / relative).open("rb") as handle:
                        shutil.copyfileobj(handle, stage)
                    stage.flush()
                    os.link(stage.name, target)
                published.append(target)
        except OSError:
            for target in reversed(published):
                target.unlink()
            raise
        installed += len(group) - 1
    return installed


if __name__ == "__main__":
    import sys

    precompile(Path(sys.argv[1]))
