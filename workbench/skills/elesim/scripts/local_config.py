"""Prepare an isolated local Sim, Pilot and UI configuration in a new run directory."""
import argparse
from pathlib import Path
import tempfile

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, type=int, choices=range(0, 102), metavar="0..101")
    parser.add_argument("--go2", action="store_true")
    args = parser.parse_args()
    source = Path("payload/config")
    app_path = source / "sim/config.yaml"
    app = yaml.safe_load(app_path.read_text())
    sim = app["simulation"]
    sim["runtime"].update(use_go2=args.go2, use_hardware=False)
    for group, key in [(sim["assembly"], "build_dir"), (sim["cameras"]["hand_eye"], "config")]:
        group[key] = str((app_path.parent / group[key]).resolve(strict=True))
    for name in ("observer", "hand_eye"):
        sim["cameras"][name].update(width=640, height=360)
    parent = Path("workbench/evidence/generated")
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="ctl-", dir=parent))
    for src, dst in [("sim/runtime.yaml", "sim.yaml"), ("ui/default.yaml", "ui.yaml"),
                     ("pilot/runtime.yaml", "pilot.yaml")]:
        data = yaml.safe_load((source / src).read_text())
        data["dds"].update(system_id=run.name, domain_id=args.domain, network_interface="lo",
                           discovery_mode="static", static_peers=["127.0.0.1"])
        if dst == "ui.yaml":
            data["presentation"].update(use_go2=args.go2, use_hardware=False)
        (run / dst).write_text(yaml.safe_dump(data))
    (run / "app.yaml").write_text(yaml.safe_dump(app))
    print(run)


if __name__ == "__main__":
    main()
