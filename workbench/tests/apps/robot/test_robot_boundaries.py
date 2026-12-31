from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
ROBOT_ROOT = REPO_ROOT / "payload" / "runtime" / "native" / "robot" / "app" / "elesim_robot"


def _imports():
    for path in sorted(ROBOT_ROOT.rglob("*.py")):
        package = ".".join(path.parent.relative_to(ROBOT_ROOT.parent).parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    yield path.relative_to(ROBOT_ROOT), node.lineno, item.name
            elif isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                for item in node.names:
                    yield path.relative_to(ROBOT_ROOT), node.lineno, f"{module}.{item.name}"


def test_robot_has_no_monolith_or_sibling_imports() -> None:
    forbidden = {"engine", "apps", "builders", "elesim_pilot", "elesim_sim", "elesim_ui"}
    violations = [
        f"{path}:{line}: {name}" for path, line, name in _imports()
        if name.split(".", 1)[0] in forbidden
    ]
    assert not violations, "\n".join(violations)


def test_only_the_dedicated_daemon_imports_the_unitree_ros2_bridge() -> None:
    bridge = "elesim_robot.go2.unitree_ros2_bridge"
    importers = {
        str(path) for path, _, name in _imports()
        if path != Path("go2/unitree_ros2_bridge.py")
        and (name == bridge or name.startswith(bridge + "."))
    }
    assert importers == {"go2/unitree_bridge_daemon.py"}


def test_private_lidar_subscription_and_inspection_stay_in_the_bridge():
    owners = {
        "elesim_robot.go2.lidar_bridge": "go2/unitree_ros2_bridge.py",
        "elesim_robot.go2.lidar_inspect": "go2/unitree_bridge_daemon.py",
    }
    imports = list(_imports())
    for module, owner in owners.items():
        assert {str(path) for path, _, name in imports
                if name == module or name.startswith(module + ".")} == {owner}
    assert {str(path) for path, _, name in imports if name.startswith("sensor_msgs.msg.")} == {
        "go2/lidar_bridge.py", "go2/lidar_inspect.py",
    }
