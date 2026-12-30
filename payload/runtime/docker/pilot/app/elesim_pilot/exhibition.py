"""Run the exhibition Pilot with just the mounted arm and camera relays."""
from __future__ import annotations

import argparse
from pathlib import Path

from elesim_protocol.tracing import configure_tracing, shutdown_tracing
from elesim_protocol.exhibition import motion_target
from .config import load_runtime_role_config
from .demo_control import DemoArm, DemoConnection, DemoControl
from .demo_cycle import DemoTrajectory
from .main import _CONFIG_ROOT
from .pick import ControlClient
from .robot.arm.iklib.solver import load_solver_context
from .robot.arm.predicted_manual import LIBRARY
from .shutdown import graceful_sigterm


def build(config, runtime_config, *, library=LIBRARY):
    role = load_runtime_role_config(str(runtime_config))
    target = motion_target(role.dds.system_id)
    sim_only = target == "sim-default"
    if (role.role, role.endpoint_id) != ("pilot", "pilot-main") or role.active_target not in ("sim-default", target):
        raise ValueError(f"Demo Pilot requires pilot-main and {target}")
    bundle, context = load_solver_context(str(config))
    link = ControlClient(cfg=bundle.mapping_config)
    wire = {} if sim_only else role.rgbd["wire"]
    connection = DemoConnection(
        pilot_id=role.endpoint_id, initial_target=target, ui_id="ui-main",
        mapping=bundle.mapping_config, state_sink=link, dds_settings=role.dds,
        rgbd_topic=wire.get("topic", ""), rgbd_right_topic=wire.get("right_topic", ""),
    )
    arm = DemoArm(bundle, context, link)
    folder = Path(config).resolve().parent
    path = DemoTrajectory(connection, arm, arm.state,
                          model_dir=folder / bundle.ik_config.curobo_model,
                          world_path=folder / bundle.ik_config.curobo_world)
    control = DemoControl(arm, connection, path, bundle.hardware_config, wire=wire,
                          library=library, imu_models=folder / "imu_models")
    return connection, path, control


def main():
    parser = argparse.ArgumentParser(description="EleSim Demo Pilot")
    parser.add_argument("--config", type=Path, default=_CONFIG_ROOT / "config.yaml")
    parser.add_argument("--runtime-config", type=Path, default=_CONFIG_ROOT / "runtime.yaml")
    args = parser.parse_args()
    connection, path, control = build(args.config, args.runtime_config)
    with graceful_sigterm():
        configure_tracing("elesim-demo-pilot", local_log=True)
        try:
            connection.start()
            print(f"[demo] Pilot ready. Waiting for {connection.desired_target}, UI and explicit approval", flush=True)
            connection.thread.join()
            raise RuntimeError("Pilot DDS thread stopped")
        except KeyboardInterrupt:
            pass
        finally:
            try:
                path.request_cancel()
                connection.close()
            finally:
                control.close()
                shutdown_tracing()


if __name__ == "__main__":
    main()
