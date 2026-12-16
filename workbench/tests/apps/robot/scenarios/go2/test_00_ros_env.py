import sys

from elesim_robot.go2 import ros_env


def test_ros_import_hint_mentions_setup_bash():
    hint = ros_env.ros_import_hint(config_workspace="~/unitree_ros2")
    assert "~/unitree_ros2/install/setup.bash" in hint
    assert "unitree_api" in hint


def test_bootstrap_ignores_missing_roots_and_adds_workspace_once(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.delenv("AMENT_PREFIX_PATH", raising=False)
    candidates = ros_env._candidate_workspace_roots
    # Ignore installed ROS trees without bypassing config_workspace selection.
    def local_roots(workspace):
        return [path for path in candidates(workspace) if path == workspace]

    monkeypatch.setattr(ros_env, "_candidate_workspace_roots", local_roots)
    root = str(tmp_path / "workspace")
    before = sys.path.copy()
    assert ros_env.bootstrap_ros_python_path(config_workspace=root) == []
    assert sys.path == before

    tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    dist = tmp_path / "workspace/install/unitree_api/local/lib" / tag / "dist-packages"
    dist.mkdir(parents=True)
    assert ros_env.bootstrap_ros_python_path(config_workspace=root) == [str(dist)]
    assert ros_env.bootstrap_ros_python_path(config_workspace=root) == []
    assert sys.path == [str(dist), *before]
