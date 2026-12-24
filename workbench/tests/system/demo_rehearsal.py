"""Run the headless trial through the selected installation's normal UI service."""
from __future__ import annotations

import os
from pathlib import Path
import sys

from installer.demo.containers import Services, bind
from installer.demo.engine import invoke, output
from installer.demo.ownership import Installation
from installer.demo.site import Site


class TrialUI(Services):
    def _start(self, role, service, image_id):
        if role == "ui":
            env = service["environment"]
            if env["ELESIM_DEMO_TRIAL"] != "1" and env["ELESIM_DEMO_SIM_ONLY"] != "1":
                raise RuntimeError("Trial only")
            pointer = "--pointer" in sys.argv
            window = pointer or "--window" in sys.argv
            if window and sys.argv[1:] != ["--sim-only", "--pointer" if pointer else "--window"]:
                raise ValueError("Window tests require --sim-only and exactly one of --pointer or --window")
            if not window:
                service["volumes"] = [m for m in service["volumes"] if m["target"] == "/demo"]
            script = "demo_screen.py" if window else "demo_probe.py"
            if pointer:
                script = "demo_pointer.py"
            service["volumes"].append(bind(Path(__file__).resolve().with_name(script),
                                           "/trial.py"))
            service["entrypoint"] = ["/bin/bash", "-ec", "source /opt/ros/humble/setup.bash && "
                                     "source /opt/elesim/ros/install/setup.bash && "
                                     'exec python3 -u /trial.py "$$@"', "probe"]
            service["command"] = sys.argv[1:]
        return super()._start(role, service, image_id)


def main():
    os.umask(0o077)
    inst = Installation(os.environ.get("ELESIM_DEMO_HOME", Path.home()/".local/share/elesim-demo"))
    with inst.lock():
        base = Site.load(inst.root/"site.yaml")
        site = base.simulation() if "--sim-only" in sys.argv else base.rehearsal()
        ops = TrialUI(inst, inst.current())
        ops.up(site, ["ui"])
    meta = ops._owned("ui")
    try:
        invoke([*ops.docker, "logs", "-f", meta["Id"]])
        return int(output([*ops.docker, "wait", meta["Id"]]))
    finally:
        with inst.lock():
            if ops._owned("ui")["Id"] == meta["Id"]:
                ops.down(["ui"])


if __name__ == "__main__":
    raise SystemExit(main())
