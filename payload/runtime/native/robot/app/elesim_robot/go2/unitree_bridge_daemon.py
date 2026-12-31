#!/usr/bin/env python3
"""Dedicated Unitree DDS process; Robot communicates with it only over UDS."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path
from xml.sax.saxutils import quoteattr

from elesim_robot.config import load_config
from elesim_robot.go2.unitree_ipc import UnitreeBridgeServer
from elesim_robot.go2.unitree_ros2_bridge import UnitreeRos2Bridge


def _default_config() -> Path:
    for root in Path(__file__).resolve().parents:
        candidate = root / "payload/config/robot/default.yaml"
        if candidate.is_file():
            return candidate
    return Path("/etc/elesim/robot.yaml")


PROJECT_CONFIG = _default_config()
_WORKSPACE_READY = "ELESIM_UNITREE_WORKSPACE_READY"


def _notify_systemd_ready() -> None:
    address = os.environ.get("NOTIFY_SOCKET", "")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
        notifier.connect(address)
        notifier.sendall(b"READY=1")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EleSim Unitree local DDS bridge", allow_abbrev=False)
    parser.add_argument(
        "--config",
        default=os.environ.get("ELESIM_ROBOT_CONFIG", str(PROJECT_CONFIG)),
    )
    parser.add_argument(
        "--inspect-lidar", action="store_true",
        help="Observe private LiDAR and IMU metadata for five seconds without starting control or IPC.",
    )
    return parser


def _apply_unitree_environment(*, interface: str, domain_id: int) -> None:
    name = str(interface).strip()
    if not name:
        raise ValueError("Unitree network interface is required")
    os.environ["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
    os.environ["ROS_DOMAIN_ID"] = str(int(domain_id))
    os.environ["ROS_LOCALHOST_ONLY"] = "0"
    os.environ["CYCLONEDDS_URI"] = (
        "<CycloneDDS><Domain Id=\"any\"><General><Interfaces>"
        f"<NetworkInterface name={quoteattr(name)} />"
        "</Interfaces></General></Domain></CycloneDDS>"
    )
    for key in (
        "ROS_SECURITY_ENABLE",
        "ROS_SECURITY_STRATEGY",
        "ROS_SECURITY_KEYSTORE",
        "ROS_SECURITY_ENCLAVE_OVERRIDE",
        "ROS_SECURITY_ROOT_DIRECTORY",
        "ELESIM_DDS_STATIC_PEERS",
        "ELESIM_DDS_NETWORK_INTERFACE",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
    ):
        os.environ.pop(key, None)


def _source_workspace_environment(workspace: str) -> Path | None:
    configured = str(workspace).strip()
    if not configured:
        return None
    setup = Path(configured).expanduser().resolve() / "install/setup.bash"
    if not setup.is_file():
        raise RuntimeError(f"Unitree ROS 2 workspace setup is missing: {setup}")
    result = subprocess.run(
        [
            "/bin/bash",
            "-c",
            # Colcon/ament setup scripts read optional unset variables.
            # Keep source failures fatal without enabling nounset here.
            'set -eo pipefail; set +u; source "$1"; env -0',
            "unitree-workspace",
            str(setup),
        ],
        check=False,
        capture_output=True,
        timeout=15.0,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-1000:]
        raise RuntimeError(f"failed to source Unitree workspace: {detail}")
    for entry in result.stdout.split(b"\0"):
        if not entry or b"=" not in entry:
            continue
        key, value = entry.split(b"=", 1)
        os.environ[os.fsdecode(key)] = os.fsdecode(value)
    return setup


def _ensure_workspace_environment(workspace: str, *, config_path: str, inspect_lidar: bool = False) -> None:
    configured = str(workspace).strip()
    if not configured:
        return
    setup = Path(configured).expanduser().resolve() / "install/setup.bash"
    if os.environ.get(_WORKSPACE_READY) == str(setup):
        return
    _source_workspace_environment(configured)
    os.environ[_WORKSPACE_READY] = str(setup)
    os.execve(
        sys.executable,
        [
            sys.executable,
            "-m",
            "elesim_robot.go2.unitree_bridge_daemon",
            *(["--inspect-lidar"] if inspect_lidar else []),
            "--config",
            str(Path(config_path).expanduser().resolve()),
        ],
        dict(os.environ),
    )


def _run() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    stop_event = threading.Event()

    def stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    if not config.go2.is_active(use_go2=config.use_go2):
        if args.inspect_lidar:
            raise SystemExit("LiDAR inspection requires an enabled Go2 bridge in the Robot configuration.")
        _notify_systemd_ready()
        while not stop_event.wait(1.0):
            pass
        return

    assert config.go2.ros_domain_id is not None  # Enforced by schema v4.
    _ensure_workspace_environment(
        config.go2.ros_workspace, config_path=args.config, inspect_lidar=args.inspect_lidar,
    )
    _apply_unitree_environment(
        interface=config.go2.network_interface,
        domain_id=int(config.go2.ros_domain_id),
    )
    if args.inspect_lidar:
        from elesim_robot.go2.lidar_inspect import inspect_lidar

        report = inspect_lidar(stop_event, domain_id=int(config.go2.ros_domain_id))
        print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)
        return
    backend = UnitreeRos2Bridge(config.go2)
    UnitreeBridgeServer(
        config.go2, config.safety, backend, on_ready=_notify_systemd_ready,
    ).serve_forever(stop_event)


def main() -> None:
    _run()


if __name__ == "__main__":
    main()
