"""Build D2 input bindings only. No teacher, scoring, registration or execution."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app"))

from ..analysis.go2_gen2_deadline_transfer_pairs import contents, read, require
from ..experiments.go2_gen2_deadline_contract import SEEDS, V10, digest
from . import go2_gen2_deadline_panels as panels
from . import go2_gen2_deadline_teacher_inputs as inputs
from . import go2_gen2_deadline_training_selection as judge
from .go2_gen2_deadline_bundle import write


PHASE = "go2_gen2_phase_worker.py"
MOUNT = Path("/home/hckang/ws/newsim/diagnostics/go2-gen2-v2-field413")
BINDING = "97741b7a4acaca70ff0759dc8943837e9110dae1ff14cac098481c2146ef1f6b"


def _sources(base, seed, parent):
    tag = f"dr{seed}"
    relative = Path(f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz")
    actor = dict(checkpoint=base/relative, pin=V10[seed], remote=MOUNT/relative, variant="actor")
    template = base/"v2-dev994"/tag/"worker"
    require(parent["spec"]["seed"] == seed and parent["spec"]["roles"] == "controls"
            and parent["code"] == judge.BASELINE_CODE and len(parent["modules"]) == 37,
            "wrong 1206 baseline")
    # Recover the *complete* original role, including the actor/off pair and
    # its mount paths. Never trust paths supplied by a new candidate or job.
    public = {key: read(base/"v2-qualification1182"/(key+".json"), parent["inputs"][key])
              for key in ("m2-weak", "m2-new")}
    with TemporaryDirectory(prefix="teacher-parent-") as tmp:
        src = Path(tmp)
        pin = panels.stage(template, src, public, [actor, dict(actor, variant="off")])
        role = read(src/"role.json", parent["role"])
        require(pin == parent["role"] and role["modules"] == parent["modules"]
                and role["inputs"] == parent["inputs"] and role["pins"]["panels"] == parent["plans"],
                "different 1206 role, inputs or mount")
    return template, actor


def _code(modules, phase, pins, parent):
    """All modules must agree with 1206 after undoing just one bound literal."""
    require(len(modules) == 37 and set(modules) == set(parent["modules"])
            and {k for k in modules if modules[k] != parent["modules"][k]} == {PHASE}
            and sha256(phase).hexdigest() == modules[PHASE], "changed D2 modules")
    literal = f"FROZEN = {pins!r}".encode()
    require(phase.count(literal) == 1 and literal in phase.splitlines(), "changed role literal")
    normalized = phase.replace(literal, b"FROZEN = None")
    require(digest(modules | {PHASE: sha256(normalized).hexdigest()}) == parent["code"],
            "changed D2 reader outside FROZEN")


def _build(base, seed, number, parent, groups):
    template, actor = _sources(base, seed, parent)
    with TemporaryDirectory(prefix="teacher-binding-") as tmp:
        src = Path(tmp)
        role_pin = panels.stage(template, src, groups, [actor])
        role = read(src/"role.json", role_pin)
        modules = {k: contents(src/"worker"/k, pin) for k, pin in role["modules"].items()}
        pins = panels._bound_order(src/"worker"/PHASE, role["pins"])
        _code(role["modules"], modules[PHASE], pins, parent)
        require(pins["roles"] == {"actor": dict(actor=V10[seed], seed=seed, legacy=False)}
                and pins["split"] == "screen" and role["inputs"] == {k:digest(v) for k,v in groups.items()},
                "unexpected actor or source input")
        batches, signatures = {}, {}
        for key, panel_pin in zip(groups, pins["panels"], strict=True):
            batch = read(src/"plans"/(key+".json"), panel_pin)
            require(len(batch) == 4 and panel_pin not in parent["plans"], "wrong training panel")
            for entry, row in zip(batch, groups[key], strict=True):
                require(entry == dict(row, name="actor-"+row["name"], robust=entry["robust"])
                        and entry["robust"]["sha256"] == V10[seed]
                        and entry["robust"]["path"] == str(actor["remote"])
                        and entry["deadline_trial"]["training_only"] is True
                        and inputs.frozen.original(entry) == inputs.frozen.original(row),
                        "changed teacher physical input")
            batches[key] = batch
            signatures[key] = dict(panel_sha256=panel_pin, rows=[digest(r) for r in batch],
                                   scenes=[r["scene"] for r in batch], inputs=role["inputs"][key])
        require(pins["rows"] == [v for item in signatures.values() for v in item["rows"]]
                and len(set(pins["rows"])) == 8, "different frozen panel order or duplicate")
    summary = dict(seed=seed, actor=V10[seed], mount=str(actor["remote"]), parent_job=number,
                   parent_role=parent["role"], role_sha256=role_pin, code=parent["code"],
                   phase_sha256=role["modules"][PHASE], panels=signatures)
    return dict(panels=batches, modules=modules, role=role), summary


def prepare(base):
    """Return two in-memory stage trees and a JSON-compatible digest ledger."""
    base = Path(base)
    rows, source = inputs.prepare(base)
    prior = read(base/"v2-frozen1206/inputs.json", inputs.PARENT)
    groups = {"teacher-"+mode: [r for r, rec in zip(rows, source["records"], strict=True)
                               if rec["mode"] == mode] for mode in ("G", "H")}
    stages, workers = {}, {}
    for seed, number in zip(SEEDS, ("120610", "120620"), strict=True):
        stages[seed], workers[f"dr{seed}"] = _build(base, seed, number, prior["jobs"][number], groups)
    manifest = dict(input_only=True, training_only=True, execute=False, train=False, promote=False,
                    sealed=False, path="D2", inputs=source["sha256"], parent=inputs.PARENT,
                    full_separation_proven=False, legacy_without_family=source["legacy_without_family"],
                    workers=workers)
    require(digest(manifest) == BINDING, "different D2 teacher input binding")
    return stages, dict(manifest, sha256=BINDING)


def stage(base, destination):
    """Materialize only D2 plans, roles and workers in a new directory."""
    stages, info = prepare(base)
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    for seed, data in stages.items():
        root = destination/f"dr{seed}"
        role = data["role"]
        for index, (key, batch) in enumerate(data["panels"].items()):
            require(write(root/"plans"/(key+".json"), batch) == role["pins"]["panels"][index],
                    "different staged panel")
        for name, raw in data["modules"].items():
            require(write(root/"worker"/name, raw) == role["modules"][name], "different staged source")
        require(write(root/"role.json", role) == info["workers"][root.name]["role_sha256"]
                and judge._check_code(root, role) == judge.BASELINE_CODE, "different staged role")
    return info


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path, metavar="BASE")
    print(json.dumps(prepare(cli.parse_args().base)[1], sort_keys=True, allow_nan=False))
