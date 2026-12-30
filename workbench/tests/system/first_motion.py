"""Launch fresh, role-isolated Pilot, UI and Genesis processes for a first-motion test."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

import yaml


ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / "payload/runtime"
PILOT_CONFIG = ROOT / "payload/config/pilot"


def _role_env(role):
    # Retain the installed ROS overlay, isolating application source roots.
    paths = [ROOT, RUNTIME / "common/protocol", RUNTIME / "docker" / role / "app"]
    paths.extend(Path(entry) for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                 if entry and not Path(entry).resolve().is_relative_to(RUNTIME))
    return dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
                CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OMP_NUM_THREADS="1", ELESIM_RESIDUAL_CALIBRATION="")


def _stop(child, grace):
    if child.poll() is not None:
        return
    if grace:
        try:
            child.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass
    child.terminate()
    try:
        child.wait(timeout=8.)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def _settings(root, system, sros2):
    from elesim_protocol import DdsRuntimeSettings
    from .smoke_instance_isolation import _LOOPBACK

    vendor = root / "dds.xml"
    vendor.write_text(_LOOPBACK.format(tag=system))
    if sros2:
        from .smoke_instance_isolation import _prepare
        return {identity.role: asdict(settings) for identity, settings in _prepare(root, system)}
    settings = DdsRuntimeSettings(system_id=system, domain_id=179, vendor_config=str(vendor))
    return {role: asdict(settings) for role in ("pilot", "sim", "ui")}


def run_scenario(output, module, name, *, sros2):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected a fresh evidence directory: {output}")
    system = name + "_" + uuid.uuid4().hex[:10]
    with TemporaryDirectory(prefix="arm-dds-") as private, ExitStack() as stack:
        root = Path(private)
        dds = _settings(root, system, sros2)
        runtime = yaml.safe_load((PILOT_CONFIG / "runtime.yaml").read_text())
        runtime["runtime"].update(endpoint_id=system + "-pilot", active_target=system + "-sim")
        runtime["dds"].update(dds["pilot"], node_key=system + "-pilot")
        for topic, label in (("topic", "frame"), ("right_topic", "right"), ("left_preview_topic", "left_preview")):
            runtime["rgbd"]["wire"][topic] = f"/elesim/{system}/rgbd/{label}"
        config = root / "runtime.yaml"
        config.write_text(yaml.safe_dump(runtime))
        children = {}

        def start(role, *args):
            if not args:
                args = (module, "--output", output, "--role", role, "--settings", json.dumps(dds[role]))
            log = stack.enter_context((output / f"{role}.log").open("w"))
            child = subprocess.Popen([sys.executable, "-u", "-m", *args], cwd=ROOT, env=_role_env(role),
                                     stdout=log, stderr=subprocess.STDOUT)
            stack.callback(_stop, child, 8. if role == "sim" else 0.)
            children[role] = child

        def wait(stage, ready, seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                for role, child in children.items():
                    rc = child.poll()
                    if rc is not None and (role != "ui" or rc):
                        raise RuntimeError(f"{role} exited {rc} during {stage}. See {output / (role + '.log')}")
                if ready():
                    return
                time.sleep(.05)
            raise TimeoutError(f"{stage} timed out. See {output}")

        # Initialize the scene before Pilot boots. No motion writer may be
        # primed by a setup move, a second request or a previous session.
        start("sim")
        stack.callback((output / "stop").touch)
        wait("Genesis startup", (output / "ready.json").is_file, 300.)
        start("pilot", "elesim_pilot.main", "--config", PILOT_CONFIG / "config.yaml",
              "--runtime-config", config, "--trajectory-dir", output / "trajectories",
              "--scan-output-root", output / "scenes")
        start("ui")
        wait(name, lambda: children["ui"].poll() == 0 and (output / "sim.json").is_file(), 205.)
        pilot_log = (output / "pilot.log").read_text()
        assert pilot_log.count("event=target state=selected ") == 1
        assert "event=target state=lost " not in pilot_log and "event=target state=released " not in pilot_log
        return system, json.loads((output / "sim.json").read_text())


def main(description, run, sim, ui):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sros2", action="store_true", help="Use temporary role-specific SROS2 enclaves")
    parser.add_argument("--role", choices=("ui", "sim"), help=argparse.SUPPRESS)
    parser.add_argument("--settings", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.role:
        from elesim_protocol import DdsRuntimeSettings
        driver = sim if args.role == "sim" else ui
        driver(args.output.resolve(), DdsRuntimeSettings(**json.loads(args.settings)))
    else:
        run(args.output.resolve(), sros2=args.sros2)
