"""Build a private WQ impact diagnostic on top of the phase862overlap worker.

Only return new bytes. The caller owns the separate bench input directory and
the full inventory comparison, including the image, model, actors and plan.
"""
import ast
from hashlib import sha256
from pathlib import Path

if __package__:
    from . import go2_gen2_phase_bundle as phase
else:
    import go2_gen2_phase_bundle as phase


PARENT = {
    **phase.PARENT, **phase.SOURCES,
    "go2_gen2_run.py": "eae59772aa33cf5435754e64666fbe762296062b673e0619f87623ffd767958c",
    "go2_compound_trial.py": "49275a20abeb2bc7ea8936a71382af12e10b00d8cf9c3d135ca59c5dfdfeaa5a",
    "go2_gen2_physics.py": "f2ebf652d1b14d0f2c3f469b2bcef646859e271901861ff9eba89a2129b6033f",
    "go2_gen2_wrench.py": "62b6b397bf2b0d5f28862c907a8bc58f233f909d158901e846dfdd7b21de9d9b",
    "go2_repair_finish.py": "8545460cf1262488ac632629b53c2827d6b31e323931b1854abe7850ded93381",
}
SOURCES = {
    "go2_gen2_phase_impact.py": "08ab6f96d7a4fa0ac95a9b795f972f057d12c018a1203e229857380354051bc6",
    "go2_gen2_impact.py": "3b987d656bca3e3f20f431d65451f1bba2ce02fd5472a07eab925f0cd1178f09",
    "go2_gen2_impact_trace.py": "76e56eee83a6fbb00fdce4bd65b36eae4087b8e7a743fb2cc27e7cf81c06bc4b",
    "go2_gen2_physics.py": "9d603a8773c581513c38ffe99809a6f42caf30a32dcf4b4679d04b77c4caf8b1",
    "go2_gen2_replay.py": "d1880e661f8f4dedfac0741be892f716f7189a881e8b3dc86f7c61e263ae72a9",
}


def _hooks(name, raw):
    lines = raw.decode().splitlines()
    if name == "go2_gen2_run.py":
        load = "trials=json.loads(args.plan.read_text())"
        phase._line(lines, load, [load, "from go2_gen2_phase_impact import check_panel",
                                  "check_panel(trials)"])
        phase._line(lines, "from go2_gen2_phase_worker import assembly",
                    ["from go2_gen2_phase_impact import assembly"])
    elif name == "go2_compound_trial.py":
        load = "plan=json.loads(args.plan.read_text()) if args.plan else cases(args.paths)"
        phase._line(lines, load, [load, "from go2_gen2_phase_impact import check_panel, separate",
                                  "check_panel(plan)"])
        # Hide the schedule and even the instrumentation suffix before any
        # control object or path validator sees this trial.
        phase._line(lines, "case, evidence = registration(case, plan_hash, freeze)", [
            "record, evidence = registration(case, plan_hash, freeze)",
            "case, impacts = separate(record)"])
        phase._line(lines, "from go2_gen2_physics import Probe",
                    ["from go2_gen2_impact_trace import ImpactTrace"])
        phase._line(lines, "physics_probe = Probe(case, scene, robot, ab)",
                    ["physics_probe = ImpactTrace(impacts, case, stop_tick, scene, robot, ab)"])
        phase._line(lines, 'if case.get("gen2_replay"):', ['if record["gen2_replay"]:'])
        phase._line(lines, "name=case['name']", ["case=record", "name=case['name']"])
    elif name == "go2_gen2_impact_trace.py":
        # Reconstruct the registered 100 Hz retiming, including the part after
        # release. The older probe's q series alone would move at the wrong time.
        phase._line(lines, "self.q = trajectory(case)", [
            "from go2_gen2_phase_worker import arm_targets", "self.q = arm_targets(case)"])
    else:
        raise ValueError("unexpected impact hook source")
    return ("\n".join(lines)+"\n").encode()


def _read(root, pins):
    data = {}
    for name, pin in pins.items():
        path = Path(root)/name
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing WQ impact source "+name)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("changed WQ impact source "+name)
        data[name] = raw
    return data


def modules(parent, source):
    """Read the verified phase862 experiments folder and new experiment sources."""
    old, new = _read(parent, PARENT), _read(source, SOURCES)
    # Keep the frozen physics helpers and its phase-aware Probe intact. Add
    # only the general external-wrench adapter, using the same injection API.
    physics = new["go2_gen2_physics.py"].decode()
    wrench, = [n for n in ast.parse(physics).body
               if isinstance(n, ast.ClassDef) and n.name == "WrenchTrace"]
    new["go2_gen2_physics.py"] = (old["go2_gen2_physics.py"] + b"\n\n"
                                   + ast.get_source_segment(physics, wrench).encode() + b"\n")
    for name in ("go2_gen2_run.py", "go2_compound_trial.py"):
        new[name] = _hooks(name, old[name])
    trace = "go2_gen2_impact_trace.py"
    new[trace] = _hooks(trace, new[trace])
    result = {}
    for name, raw in new.items():
        compile(raw, name, "exec")
        path = Path(parent)/name
        if name not in old and (path.exists() or path.is_symlink()):
            if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
                raise ValueError("unexpected existing impact module "+name)
            continue
        result[name] = raw
    return result
