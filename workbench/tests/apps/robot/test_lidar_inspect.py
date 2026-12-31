"""Read-only private bridge diagnostics with a fake ROS graph and clock."""
import json
import os
import sys
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from elesim_robot.go2 import lidar_inspect as inspect
from elesim_robot.go2 import unitree_bridge_daemon as daemon
from elesim_robot.go2.config import Go2HardwareConfig


@patch.dict(os.environ)
def test_workspace_reexec_cannot_drop_read_only_mode(monkeypatch, tmp_path):
    source = tmp_path / "install/setup.bash"
    monkeypatch.delenv(daemon._WORKSPACE_READY, raising=False)
    monkeypatch.setattr(daemon, "_source_workspace_environment", lambda _: source)
    calls = []
    monkeypatch.setattr(os, "execve", lambda *args: calls.append(args))
    config = str(tmp_path / "with spaces.yaml")
    daemon._ensure_workspace_environment(str(tmp_path), config_path=config, inspect_lidar=True)
    executable, argv, env = calls.pop()
    assert argv == [executable, "-m", daemon.__name__, "--inspect-lidar", "--config", config]
    assert env[daemon._WORKSPACE_READY] == str(source)
    daemon._ensure_workspace_environment(str(tmp_path), config_path=config, inspect_lidar=True)
    assert not calls


@pytest.mark.parametrize("enabled,use_go2", [(True, True), (True, False), (False, True)])
def test_cli_never_starts_motion_ipc_or_systemd(monkeypatch, capsys, enabled, use_go2):
    config = Go2HardwareConfig(enabled=enabled, ros_workspace="/private/workspace", network_interface="ut0",
                               ros_domain_id=18, stand_on_start="stand_up", gait_on_start="trot_run")
    calls = []

    def accept_config(path):
        assert path == "/private/config.yaml"
        return NS(go2=config, use_go2=use_go2)

    def forbidden(*args, **kwargs):
        pytest.fail("read-only inspection entered a service or control path")

    def sample(stop, *, domain_id):
        calls.append(("sample", domain_id))
        assert not stop.is_set()
        return {"cloud": {"messages": 2}, "imu": {"messages": 1}}

    monkeypatch.setattr(sys, "argv", ["bridge", "--inspect-lidar", "--config", "/private/config.yaml"])
    monkeypatch.setattr(daemon.signal, "signal", lambda *_: None)
    monkeypatch.setattr(daemon, "load_config", accept_config)
    monkeypatch.setattr(daemon, "UnitreeRos2Bridge", forbidden)
    monkeypatch.setattr(daemon, "UnitreeBridgeServer", forbidden)
    monkeypatch.setattr(daemon, "_notify_systemd_ready", forbidden)
    monkeypatch.setattr(daemon, "_ensure_workspace_environment", lambda ws, **kw: calls.append((ws, kw)))
    monkeypatch.setattr(daemon, "_apply_unitree_environment", lambda **kw: calls.append(("env", kw)))
    monkeypatch.setattr(inspect, "inspect_lidar", sample)
    if not enabled or not use_go2:
        with pytest.raises(SystemExit, match="enabled Go2"):
            daemon.main()
        assert not calls
        return
    daemon.main()
    assert calls == [
        ("/private/workspace", dict(config_path="/private/config.yaml", inspect_lidar=True)),
        ("env", dict(interface="ut0", domain_id=18)), ("sample", 18)]
    assert json.loads(capsys.readouterr().out) == {"cloud": {"messages": 2}, "imu": {"messages": 1}}


def test_cli_does_not_override_hardware_or_topic_settings():
    for option in ("--enable-go2", "--topic", "--domain-id", "--duration"):
        with pytest.raises(SystemExit):
            daemon._parser().parse_args(["--inspect-lidar", option, "1"])


class _Payload:
    def __len__(self):
        return 2560

    def __getitem__(self, key):
        pytest.fail("must not read sensor values")


class _Imu:
    @staticmethod
    def get_fields_and_field_types():
        return {"orientation": "geometry_msgs/Quaternion", "angular_velocity_covariance": "double[9]"}

    @property
    def orientation(self):
        pytest.fail("must not read IMU samples")


def _sample(cloud, tick):
    msg = NS() if cloud else _Imu()
    sec, ns = [(100, 0), (100, 0), (0, 0), (100, 100_000_000)][tick]
    msg.header = NS(frame_id="laser" if tick < 3 else "changed", stamp=NS(sec=sec, nanosec=ns))
    if cloud:
        msg.fields = [NS(name="x", datatype=7, offset=0, count=1)] * 65
        msg.width, msg.height = 80, 2
        msg.point_step, msg.row_step = 16, 1280
        msg.is_bigendian, msg.is_dense, msg.data = False, True, _Payload()
    return msg


@pytest.fixture
def graph(monkeypatch):
    state = NS(elapsed=0., callbacks={}, events=[], stop=Event(), tick=0, publish=True, fail=False)

    class Context:
        def init(self, *, args, domain_id):
            assert args == [] and domain_id == 18
            state.context = self

        def ok(self):
            return True

        def shutdown(self):
            state.events.append("context")

    class Node:
        def __init__(self, name, **kwargs):
            assert name == "elesim_unitree_lidar_inspect"
            assert kwargs == dict(context=state.context, use_global_arguments=False, enable_rosout=False,
                                  start_parameter_services=False)

        def create_subscription(self, kind, topic, callback, qos):
            assert qos.depth == 1 and qos.reliability == "BEST_EFFORT"
            assert qos.history == "KEEP_LAST" and qos.durability == "VOLATILE"
            assert kind is {"/utlidar/cloud": NS, "/utlidar/imu": _Imu}[topic]
            state.callbacks[topic] = callback

        def get_publishers_info_by_topic(self, topic):
            assert topic in state.callbacks
            if not state.publish:
                return []
            qos = NS(reliability=NS(name="RELIABLE"), durability=NS(name="VOLATILE"),
                     history=NS(name="UNKNOWN"), depth=0)
            return [NS(topic_type="sensor_msgs/msg/PointCloud2", qos_profile=qos)] * 12

        def destroy_node(self):
            state.events.append("node")

    class Executor:
        def __init__(self, *, context):
            assert context is state.context

        def add_node(self, node):
            state.node = node

        def spin_once(self, *, timeout_sec):
            assert 0. < timeout_sec <= .05
            state.elapsed += timeout_sec
            if state.fail:
                raise RuntimeError("synthetic reader failure")
            if state.publish and state.tick < 4:
                for topic, callback in state.callbacks.items():
                    callback(_sample(topic == "/utlidar/cloud", state.tick))
            state.tick += 1

        def remove_node(self, node):
            assert node is state.node
            state.events.append("detach")

        def shutdown(self, *, timeout_sec):
            assert timeout_sec <= .5
            state.events.append("executor")

    qos = NS(QoSProfile=NS, ReliabilityPolicy=NS(BEST_EFFORT="BEST_EFFORT"),
             DurabilityPolicy=NS(VOLATILE="VOLATILE"), HistoryPolicy=NS(KEEP_LAST="KEEP_LAST"))
    modules = {"rclpy": NS(create_node=Node), "rclpy.context": NS(Context=Context),
               "rclpy.executors": NS(SingleThreadedExecutor=Executor), "rclpy.qos": qos,
               "sensor_msgs": NS(), "sensor_msgs.msg": NS(Imu=_Imu, PointCloud2=NS)}
    for key, value in modules.items():
        monkeypatch.setitem(sys.modules, key, value)
    monkeypatch.setattr(inspect, "time", NS(monotonic=lambda: state.elapsed, time=lambda: 100.+state.elapsed))
    return state


def test_observes_bounded_metadata_only_and_reports_raw_clock_quality(graph):
    report = inspect.inspect_lidar(graph.stop, domain_id=18)
    assert report["duration_s"] == pytest.approx(5.) and not report["interrupted"]
    assert "Cannot infer calibration" in report["limitations"]
    assert set(graph.callbacks) == {"/utlidar/cloud", "/utlidar/imu"}
    assert graph.events == ["detach", "executor", "node", "context"]
    cloud, imu = report["cloud"], report["imu"]
    for stream in (cloud, imu):
        assert stream["messages"] == 4 and stream["received_hz"] == pytest.approx(20.)
        assert stream["invalid_stamps"] == 1 and stream["nonincreasing_stamps"] == 1
        assert stream["arrival_minus_stamp_s"] == pytest.approx({"min": .05, "max": .1})
        assert stream["frame_id"] == "changed" and stream["frame_changes"] == 1
        assert stream["publisher_count"] == 12 and len(stream["publishers"]) == 8
        assert stream["publishers"][0]["reliability"] == "RELIABLE"
    assert cloud["field_count"] == 65 and len(cloud["fields"]) == 64
    assert cloud["fields"][0] == dict(name="x", datatype=7, offset=0, count=1)
    assert (cloud["width"], cloud["height"], cloud["data_bytes"]) == (80, 2, 2560)
    assert imu["fields"] == _Imu.get_fields_and_field_types()
    assert "data" not in cloud and "orientation" not in imu
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("interrupted", [False, True])
def test_no_publisher_has_no_inferred_rate_layout_or_delay(graph, interrupted):
    graph.publish = False
    if interrupted:
        graph.stop.set()
    report = inspect.inspect_lidar(graph.stop, domain_id=18)
    assert report["interrupted"] == interrupted
    assert report["duration_s"] == pytest.approx(0. if interrupted else 5.)
    for stream in (report["cloud"], report["imu"]):
        assert not stream["messages"] and stream["received_hz"] is None
        assert stream["publishers"] == [] and "fields" not in stream
        assert stream["arrival_minus_stamp_s"] == {"min": None, "max": None}
    assert graph.events == ["detach", "executor", "node", "context"]


def test_executor_failure_still_closes_only_the_private_context(graph):
    graph.fail = True
    with pytest.raises(RuntimeError, match="synthetic reader failure"):
        inspect.inspect_lidar(graph.stop, domain_id=18)
    assert graph.events == ["detach", "executor", "node", "context"]
