"""Validate the installed engine, independently of what the wheel packaged."""
from __future__ import annotations

import filecmp
import subprocess
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path


def verify(mode: str, built: Path) -> None:
    genesis = distribution("genesis-world")
    quadrants = distribution("quadrants")
    if (genesis.version, quadrants.version) != ("1.4.5", "1.3.3"):
        raise RuntimeError("Sim engine requires Genesis 1.4.5 and Quadrants 1.3.3")
    # Check every hunk against the installed files. --force disables automatic
    # reversal of an already reversed patch. No files are changed.
    for package, name in ((genesis, "stationary_joints"), (genesis, "rigid_substeps"),
                          (quadrants, "frozen_import")):
        patch = Path(__file__).with_name(name + ".patch")
        with patch.open("rb") as stream:
            subprocess.run(["patch", "--dry-run", "--reverse", "--force", "--fuzz=0", "-p0"],
                           cwd=package.locate_file(""), stdin=stream, check=True)
    if mode == "cpu":
        return
    name = "quadrants_python" + sysconfig.get_config_var("EXT_SUFFIX")
    installed = quadrants.locate_file("quadrants/_lib/core/" + name)
    expected = built / name
    if not expected.is_file() or not expected.stat().st_size or not filecmp.cmp(
        expected, installed, shallow=False
    ):
        raise RuntimeError(f"Sim requires the native Quadrants build for {name}")


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]))
