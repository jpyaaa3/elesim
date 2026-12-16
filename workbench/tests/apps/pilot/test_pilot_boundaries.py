from __future__ import annotations

import ast
from pathlib import Path

import pytest


FORBIDDEN_IMPLEMENTATION_PATHS = (
    "elesim_pilot/robot/arm/dynamixel.py",
    "elesim_pilot/robot/go2",
    "elesim_pilot/simulation",
    "elesim_pilot/vision/sim_camera/mount.py",
    "elesim_pilot/vision/sim_camera/publisher.py",
    "elesim_pilot/vision/sim_camera/remote_control.py",
)


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
PILOT_ROOT = REPO_ROOT / "payload" / "runtime" / "docker" / "pilot" / "app"


@pytest.fixture(scope="module")
def pilot_references():
    """Parse each deployed source once, keeping only references with locations."""
    imports, literals = [], []
    paths = sorted(PILOT_ROOT.rglob("*.py"))
    assert paths, f"No Pilot sources found under {PILOT_ROOT}"
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        relative = path.relative_to(PILOT_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend((relative, node.lineno, item.name) for item in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append((relative, node.lineno, node.module))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                literals.append((relative, node.lineno, node.value))
    return imports, literals


def test_pilot_has_no_monolith_builder_or_sibling_imports(pilot_references) -> None:
    imports, _ = pilot_references
    forbidden = {"engine", "apps", "builders", "elesim_robot", "elesim_sim", "elesim_ui", "workbench"}
    violations = [
        f"{path}:{line}: {name}" for path, line, name in imports
        if name.split(".", 1)[0] in forbidden
    ]
    assert not violations, "\n".join(violations)


def test_pilot_contains_only_pilot_owned_implementations() -> None:
    root = PILOT_ROOT
    present = []
    for path in FORBIDDEN_IMPLEMENTATION_PATHS:
        candidate = root / path
        if candidate.is_file() or (candidate.is_dir() and any(candidate.rglob("*.py"))):
            present.append(path)
    assert not present, "pilot contains copied foreign-role code:\n" + "\n".join(present)


def test_pilot_does_not_recreate_legacy_runtime_directories(pilot_references) -> None:
    _, literals = pilot_references
    violations = [
        f"{path}:{line}: legacy path {fragment!r}"
        for path, line, value in literals
        for fragment in ("engine/", "configs/", "crafts/") if fragment in value
    ]
    assert not violations, "\n".join(violations)
