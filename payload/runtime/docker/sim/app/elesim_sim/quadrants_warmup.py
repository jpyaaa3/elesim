"""Warm the release's headless physics scene or GPU MPPI solver on its host."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from elesim_sim.config import AppConfigBundle, load_app_config
from elesim_sim.model_bundle import resolve_camera_profile_bundle


def _warm_mppi(bundle: AppConfigBundle) -> bool:
    config = bundle.go2_locomotion_config
    if (
        not bundle.sim_config.use_gpu or not bundle.sim_config.use_go2
        or config.mirror_from_host or config.mode != "pympc"
        or config.mpc_solver_backend != "jax_mppi"
    ):
        return False

    from elesim_sim.robot.go2.pympc_solver import PyMpcForceSolver

    # Use the runtime constructor, which synchronizes all three motor-bound
    # layouts (absent, one shared row, one row per prediction step).
    PyMpcForceSolver(
        backend=config.mpc_solver_backend,
        friction=config.mpc_optimization_friction,
        max_normal_force_n=config.mpc_fz_max_n,
        gpu_samples=config.mpc_gpu_samples,
        gpu_iterations=config.mpc_gpu_iterations,
        gpu_seed=config.mpc_gpu_seed,
    )
    return True


def _warm_single_device(config_path: str) -> None:
    # The general installation may expose all devices while an instance
    # reserves one. JAX keys executables by visible topology. Narrow only
    # this child, retaining the first device allowed by the operator.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    subprocess.run(
        [sys.executable, "-m", "elesim_sim.quadrants_warmup",
         config_path, "--jax-only", "--single-device"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=visible),
        check=True,
    )


def _warm_mppi_topologies(config_path: str, visible_devices: int) -> None:
    """Report one shared executable per successfully exercised GPU topology."""
    if visible_devices > 1:
        _warm_single_device(config_path)
    if os.environ.get("ELESIM_VERIFY_MPPI_SEED") == "1":
        # Only the parent writes this receipt, in the installer's fresh tmpfs.
        receipt = Path(os.environ["XDG_CACHE_HOME"]) / ".mppi-expected"
        with receipt.open("x", encoding="ascii") as output:
            output.write("2" if visible_devices > 1 else "1")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--cpu", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--jax-only", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    parser.add_argument("--single-device", action="store_true")
    args = parser.parse_args()

    bundle = load_app_config(args.config, mode="remote")
    if args.jax_only:
        if not args.cpu and _warm_mppi(bundle) and not args.single_device:
            import jax

            _warm_mppi_topologies(args.config, len(jax.devices("gpu")))
        return
    config = bundle.sim_config
    if args.render_only and (
        args.cpu or not config.use_gpu or config.camera_execution != "async_process"
        or not (config.sim_observer_camera_enable or
                (config.sim_camera_enable and config.hand_eye_config))
    ):
        return
    model_bundle = resolve_camera_profile_bundle(config.camera_profile)
    from elesim_sim.main import _configure_gpu_render_environment

    _configure_gpu_render_environment(use_gpu=config.use_gpu and not args.cpu, viewer=False)
    from elesim_sim.runtime import run_runtime

    start = time.monotonic()
    run_runtime(
        config_path=args.config,
        config_mode="remote",
        argv=["--no-viewer", *(["--cpu"] if args.cpu else [])],
        model_bundle=str(model_bundle),
        build_only=True,
        render_only=args.render_only,
    )
    label = "render" if args.render_only else "physics"
    print(f"[sim-cache] {label} warmup {time.monotonic() - start:.3f}s", flush=True)


if __name__ == "__main__":
    main()
