"""Export trusted, precomputed Genesis collision hulls as plain model data."""

from __future__ import annotations

import json
import pickle
from importlib.metadata import version
from pathlib import Path, PurePosixPath
import re
import tarfile


def export_seed(archive: tarfile.TarFile) -> dict:
    """Convert an archive of trusted Genesis-generated cvx files to arrays."""
    entries = {}
    for member in archive:
        parts = PurePosixPath(member.name).parts
        if member.isdir():
            continue
        if (
            not member.isfile() or len(parts) != 2
            or not re.fullmatch(r"[0-9a-f]{64}", parts[0])
            or not re.fullmatch(r"[0-9a-f]{64}\.cvx", parts[1])
        ):
            raise ValueError(f"unexpected CoACD cache entry: {member.name}")
        name = "/".join(parts)
        if name in entries:
            raise ValueError(f"duplicate CoACD cache entry: {name}")
        with archive.extractfile(member) as source:
            reference = pickle.load(source)
            result = pickle.load(source)
        entries[name] = {
            "reference_dtype": str(reference.dtype),
            "reference": reference.tolist(),
            "mesh_scale": float(result["mesh_scale"]),
            "hulls": [
                {"vertices": hull.vertices.tolist(), "faces": hull.faces.tolist()}
                for hull in result["mesh_parts"]
            ],
        }
    if not entries:
        raise ValueError("the CoACD cache archive contains no entries")
    return {
        "schema_version": 1,
        "versions": {name: version(name) for name in ("genesis-world", "coacd", "numpy", "trimesh")},
        "entries": entries,
    }


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
        seed = export_seed(archive)
    args.output.write_text(
        json.dumps(seed, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
