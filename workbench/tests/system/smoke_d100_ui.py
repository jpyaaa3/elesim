"""Drive ordinary D100 Hug 179 through the real UI, Pilot and a Genesis Sim fixture.

Run with the installed developer attachment, using a fresh evidence directory:
python3 -m workbench.tests.system.smoke_d100_ui --output workbench/evidence/generated/hug-ui-01
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import yaml


ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / "payload/runtime"
PILOT_CONFIG = ROOT / "payload/config/pilot"
PILOT_ID, SIM_ID, UI_ID = "hug-pilot", "hug-sim", "hug-ui"
DOMAIN = 179
# Frozen independently of the generator to catch a changed or uncorrected path.
CLOSURE_SHA256 = "e8fdad96808c6d3911ec1b1d70165e4cb70357d9b10c5de8d1662cbe68c7ecc4"
# Full 2,001 x 4 signed little-endian int64 targets before suppressing duplicate
# writes in Jetson's 1 Mbps serial test, run 8d88d8809001.
TICKS_SHA256 = "8e2230c04122e3f51227ac1b96dc6d34e2dcf55f4ca87fc236e8ab1628e2fa3b"


def _role_env(role):
    # Retain the installed ROS overlay, isolating application source roots.
    paths = [ROOT, RUNTIME / "common/protocol", RUNTIME / "docker" / role / "app"]
    paths.extend(Path(entry) for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                 if entry and not Path(entry).resolve().is_relative_to(RUNTIME))
    return dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
                CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OMP_NUM_THREADS="1", ELESIM_RESIDUAL_CALIBRATION="")


def _run_ui(output, system):
    from elesim_protocol import DdsRuntimeSettings
    from .hug_ui_driver import run_hug_ui

    settings = DdsRuntimeSettings(system_id=system, domain_id=DOMAIN,
                                  rmw_implementation="rmw_cyclonedds_cpp",
                                  security_profile="trusted-network")
    data = json.loads((output / "ready.json").read_text())
    result = run_hug_ui(settings, ui_id=UI_ID, pilot_id=PILOT_ID, target_xyz=data["target_xyz"])
    (output / "ui.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def _check(ui, sim):
    playback, evaluation = sim["timed_arm"], sim["evaluation"]
    assert ui["ack"]["plan_id"] == playback["id"] == evaluation["id"], (playback, evaluation)
    assert playback["state"] == "completed" and playback["tick"] == evaluation["tick"] == 2000, playback
    assert sim["count"] == 2001 and sim["plan_sha256"] == CLOSURE_SHA256, sim["plan_sha256"]
    assert sim["ticks_sha256"] == TICKS_SHA256, sim["ticks_sha256"]
    # DDS is latest-only. Verify even the samples the Pilot never received.
    linear, angular = sim["peak_stand_rms"]
    assert linear <= .01 and angular <= .05, sim["peak_stand_rms"]
    errors = sim["max_error"]
    assert len(errors) == 4 and all(0 <= value <= bound for value, bound in
                                    zip(errors, (.008, .12, .12, .12))), errors
    # Match the live parent workflow's hold test. The Sim evaluator owns
    # clearance, slip, contact-face validity and fault accounting.
    assert evaluation["success"] is True and evaluation["hold_s"] >= 5., evaluation
    assert ui["status"]["sim_hold"] == dict(success=True, hold_s=evaluation["hold_s"])
    assert f"Sim hold passed ({evaluation['hold_s']:.2f} s)" in ui["rendered_summary"], ui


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


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected a fresh evidence directory: {output}")
    system = "hug_" + uuid.uuid4().hex[:12]
    runtime = yaml.safe_load((PILOT_CONFIG / "runtime.yaml").read_text())
    runtime["runtime"].update(endpoint_id=PILOT_ID, active_target=SIM_ID)
    runtime["dds"].update(system_id=system, node_key=PILOT_ID, domain_id=DOMAIN,
                          rmw_implementation="rmw_cyclonedds_cpp", security_profile="trusted-network")
    for stream, name in (("topic", "frame"), ("right_topic", "right"), ("left_preview_topic", "left_preview")):
        runtime["rgbd"]["wire"][stream] = f"/elesim/{system}/rgbd/{name}"
    config = output / "runtime.yaml"
    config.write_text(yaml.safe_dump(runtime, sort_keys=False))

    with ExitStack() as stack:
        children = {}

        def start(role, module, *args):
            log = stack.enter_context((output / f"{role}.log").open("w"))
            child = subprocess.Popen([sys.executable, "-u", "-m", module, *args], cwd=ROOT,
                                     env=_role_env(role), stdout=log, stderr=subprocess.STDOUT)
            stack.callback(_stop, child, 8. if role == "sim" else 0.)
            children[role] = child

        def wait(stage, ready, timeout):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                for role, child in children.items():
                    rc = child.poll()
                    if rc is not None and not (role == "ui" and rc == 0):
                        raise RuntimeError(f"{role} exited {rc} during {stage}. See {output / (role + '.log')}")
                if ready():
                    return
                time.sleep(.05)
            raise TimeoutError(f"{stage} timed out. See {output}")

        # SimDdsNode spawns a child which imports the main module before
        # initializing ROS. Keep the fixture's Genesis imports off that path.
        start("sim", "workbench.tests.system.smoke_d100_ui", "--output", output, "--sim-system", system)
        stack.callback((output / "stop").touch)
        wait("Genesis startup", (output / "ready.json").is_file, 300.)
        start("pilot", "elesim_pilot.main", "--config", PILOT_CONFIG / "config.yaml",
              "--runtime-config", config, "--trajectory-dir", output / "trajectories",
              "--scan-output-root", output / "scenes")
        start("ui", "workbench.tests.system.smoke_d100_ui", "--output", output, "--ui-system", system)
        wait("Hug", lambda: children["ui"].poll() == 0 and (output / "sim.json").is_file(), 185.)
        ui, sim = (json.loads((output / name).read_text()) for name in ("ui.json", "sim.json"))
        _check(ui, sim)
        print(json.dumps(dict(system=system, request=ui["request"], phases=ui["phases"],
                              timed_arm=sim["timed_arm"], evaluation=sim["evaluation"],
                              max_error=sim["max_error"], plan_sha256=sim["plan_sha256"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ui-system", help=argparse.SUPPRESS)
    parser.add_argument("--sim-system", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ui_system:
        _run_ui(args.output.resolve(), args.ui_system)
    elif args.sim_system:
        from .hug_sim_scene import run as run_sim
        run_sim(args.output.resolve(), args.sim_system)
    else:
        run(args.output.resolve())
