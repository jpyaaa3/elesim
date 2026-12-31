"""One server-side Go2 update, with separate immutable containers per plant.

Each job is pinned to a single board by the study supervisor. Bootstrap only
uses the audited v10 checkpoint. Every later job consumes the preceding
paired replay record. Re-entry into a failed job requires a new reservation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

FILE = Path(__file__).resolve()
RESEARCH = Path("workbench/research/experiments")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    require(path.is_file() and not path.is_symlink(), str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path, obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        require(path.read_bytes() == raw, f"conflicting {path.name}")
    else:
        with path.open("xb") as out:
            out.write(raw)
    return pin(path)


def marks(destination, paths):
    with destination.open("x") as out:
        for path in paths:
            print(pin(path), " "+str(path), file=out)
    return pin(destination)


def checked(folder, name, expected=None):
    path = folder/name
    if expected:
        require(pin(path) == expected, "changed predecessor")
    subprocess.run(["sha256sum", "--quiet", "-c", name], cwd=folder, check=True)


def top_of(kit):
    return kit.parent.with_name("go2-gen2-v2-field413")


def approve(kit):
    base = kit.parent
    config = read(kit/"registration.json")
    checked(kit, "files.sha256")
    require(config["board"] == int(os.environ["GO2_BOARD"]), "reassigned GPU")
    require(config["seed"] in (226101, 226102) and 0 <= config["update"] < 6, "unknown schedule")
    for entry in ("pilot972control", "pilot972overlap"):
        prev = base/("v2-"+entry)
        checked(prev, "review.ok", config["proof"][entry])
        report = read(prev/"report.json")
        require(report["ok"] and len(report["scores"]) == 4, "no motor authority")
    evidence = base/"v2-measure983/mixed.json"
    require(pin(evidence) == config["proof"]["mixed"], "unauthenticated measurement")
    physical = read(evidence)
    for t in ("climb", "undulation"):
        require(any(v["exposed"] for k, v in physical.items() if k.startswith(t+"-")),
                f"no measured {t} exposure")
    core = base/config["core"]
    checked(core, "stage.sha256", config["source"])
    manifest = read(core/"bundle.json")
    require(manifest["mixed"] and not manifest["promote"], "unexpected study")
    require(pin(core/"reward-v5.json") == manifest["counterfactual"] and
            read(core/"reward-v5.json")["ok"], "missing controls")
    return config, core, manifest


def overlay(kit, core, manifest):
    base = kit.parent
    source = top_of(kit)/"turn965control"/RESEARCH
    prev = read(base/"v2-turn965/recipe.json")["replacements"]
    for key, value in prev.items():
        require(pin(source/key) == value, "changed fixed controller")
    files = {}
    for key, value in manifest["modules"].items():
        path = core/"worker"/key
        require(path.name == key and pin(path) == value, "changed module")
        files[key] = path
    pulse = base/"v2-pulse879"
    hooks = read(pulse/"recipe.json")["changes"]
    for key in ("go2_gen2_physics.py", "go2_gen2_impact_trace.py"):
        path = pulse/"worker"/key
        require(pin(path) == hooks[key], "different arm/wrench trace")
        files[key] = path
    return files


def clone(kit, trial, files):
    top = top_of(kit)
    dest, src = top/trial, top/"turn965control"
    require(not dest.exists() and not (top/("jobs-"+trial)).exists(), "existing physical run")

    def link(a, b):
        p = Path(a)
        return os.link(files.get(p.name, p) if p.parent == src/RESEARCH else p, b)

    for root in ("workbench", "payload"):
        shutil.copytree(src/root, dest/root, copy_function=link, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    for key, path in files.items():
        target = dest/RESEARCH/key
        if not target.exists():
            os.link(path, target)
        require(pin(target) == pin(path), "bad frozen overlay")
    (dest/"plans").mkdir()
    return dest


def prepare(kit):
    config, core, manifest = approve(kit)
    files = overlay(kit, core, manifest)
    top = top_of(kit)
    # The CPU impulse audit reconstructs surface intersections outside the
    # container. Bind its URDF to the same immutable input as the Sim stage.
    model = top/"turn965control/payload/data/models/assemblies/zed-mini"
    require(pin(model/"robot.physics.urdf") ==
            "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157",
            "different impact model")
    os.environ["GO2_TRIAL_MODEL_DIR"] = str(model)
    seed, index = config["seed"], config["update"]
    # Only the staged directory can satisfy the support modules' flat imports.
    sys.path[:0] = [str(core/"worker"), str(kit.parent/"v2-pulse879/worker"),
                    str(top/"turn965control"/RESEARCH)]
    import go2_gen2_deadline_contract as contract
    import go2_gen2_deadline_split as mixed
    import go2_gen2_deadline as policy
    import go2_gen2_deadline_train
    import go2_gen2_mixed_terrain_audit
    import go2_gen2_impact_readback
    if index:
        prev = kit.parent/config["previous"]
        receipt = read(kit.parent/"v2-deadline968"/prev.name/"result.json")
        require(receipt["state"] == "verified", "unaudited child")
        checked(prev, "review.ok", receipt["review"])
        old = read(prev/"paired.json")
        require(old["seed"] == seed and old["update"]+1 == index, "incorrect update chain")
    role = f"dr{seed}"
    original = Path(read(kit.parent/"v2-diag961/diag961overlap.auth.json")["parents"][role])
    require(pin(original) == manifest["parents"][role] == contract.V10[seed], "changed anchor")
    bindings = {}
    for tag in (role, f"nom{seed}"):
        key = f"{tag}-u{index}.json"
        event = manifest["events"][key]
        schedule = core/"plans"/key
        require(pin(schedule) == event["pin"], "unknown event schedule")
        rows = read(schedule)
        parent = Path(old["actors"][tag]["path"]) if index else original
        signature = pin(parent)
        require(not index or signature == old["actors"][tag]["pin"], "changed previous update")
        for case in rows:
            if index:
                require("sha256" not in case["train_parent"], "prebound checkpoint")
                case["train_parent"]["sha256"] = signature
            require(case["train_parent"]["sha256"] == signature, "mismatched checkpoint")
        policy.read(parent, signature, frozen=policy.anchor(rows[0]["robust"]))
        contract.validate_batch(rows)
        schedule_pin = store(kit/f"{tag}.json", rows)
        groups = mixed.groups(rows) if event["split"] else {"all": rows}
        bindings[tag] = dict(parent=str(parent), pin=signature, split=event["split"],
                             planned=event["steps"], schedule=schedule_pin, groups=list(groups))
    store(kit/"modules.json", {k: pin(p) for k, p in files.items()})
    store(kit/"bindings.json", bindings)
    return config, core, manifest, files, bindings


def installation(kit, trial):
    from workbench.research.support.go2_gen2_stage_two_dispatch import (
        ROOT, IMAGE, GPUS, PATHS, verify, inventory)
    top = top_of(kit)
    require(ROOT == Path.cwd() == top/trial, "wrong study directory")
    ctl = read(kit/"registration.json")
    source = top/"jobs-phase862overlap/optimized"
    old = verify(source)
    require(old["accepted"] and old["complete"], "reference verification failed")
    ref = dict(old["executor"], gpu_uuid=os.environ["GO2_UUID"])
    require(GPUS[ref["gpu_uuid"]] == ctl["board"] and ref["roles"]["sim"]["image_id"] == IMAGE,
            "unexpected installation")
    engine = read(top/"jobs-supportempty03/optimized/work/trials/engine.json")
    require(read(source/"work/trials/engine.json") == engine, "native engine changed")
    inputs = {k: str((ROOT/path).resolve()) for k, path in PATHS.items()}
    material = {key: inventory(Path(p)) for key, p in inputs.items()}
    approved = dict(read(kit.parent/"v2-turn965/recipe.json")["replacements"],
                    **read(kit/"modules.json"))
    for key, actual in material.items():
        baseline = old["inputs"][key]
        if key != "research":
            require(actual == baseline, "changed "+key)
            continue
        expected = {k: v["sha256"] for k, v in baseline.items()}
        expected.update(approved)
        require(set(expected) == set(actual) and all(actual[k]["sha256"] == v
                for k, v in expected.items()), "unregistered research sources")
    return ref, inputs, material


def capture(kit, trial, preflight):
    from tempfile import TemporaryDirectory
    from workbench.research.support.go2_gen2_stage_two_dispatch import (
        ROOT, IMAGE, ScreenedSim, Plan, Stage, acquire, digest)
    top = top_of(kit)
    ctl = read(kit/"registration.json")
    binding = read(kit/"bindings.json")
    entry = read(ROOT/"plans/entry.json")
    branch = binding[entry["tag"]]
    parent = Path(branch["parent"])
    require(pin(parent) == branch["pin"], "unregistered actor")
    ref, inputs, material = installation(kit, trial)
    cases = ROOT/"plans/d2.json"
    require(pin(cases) == entry["plan"] and pin(kit/(entry["tag"]+".json")) == branch["schedule"],
            "changed simulation plan")
    auth = dict(gpu_uuid=ref["gpu_uuid"], image=IMAGE, screen="supportempty03",
                screen_bundle=digest([material, ref["gpu_uuid"], IMAGE]), branch=entry["tag"],
                parent=branch["pin"], cases=pin(cases), entry=pin(ROOT/"plans/entry.json"))
    inputs.update(cases=str(cases), parent=str(parent))
    args = ("--model","{model}","--source","{research}","--config","{sim_yaml}","--plan","{cases}",
            "--output","{run}/trials","--engine","{engine}","--parent","{parent}")
    if branch["split"]:
        args += ("--deadline-collect",)
    stage = Stage("d2", "workbench.research.experiments.go2_gen2_run", args, role="sim", gpu=True,
                  timeout_s=2400, inputs=tuple(inputs), writes=("trials",),
                  runtime_sources=("sim_source", "protocol_source"))
    plan = Plan("optimized", "walking", {"probe":"deadline paired update", "optimized": True},
                inputs, {}, [stage], "trials/receipt.json")
    sys.path.insert(0, inputs["research"])
    authfile = kit/(trial+".auth.json")
    if preflight:
        # Match the bench entry point before checking the secondary flat
        # imports used by the trial. Different criteria can reject a valid
        # surface during initialization even when the later check passes.
        from workbench.research.experiments.go2_gen2_run import initialize
        from go2_gen2_deadline import Actor
        from go2_gen2_deadline_contract import contract
        rows = read(cases)
        with TemporaryDirectory(dir=kit) as tmp:
            here = Path(tmp)
            initialize(rows, here, parent)
            for c in rows:
                contract(c)
                Actor(c["robust"])
            if any("gen2_carry" in r for r in rows):
                from go2_gen2_phase_worker import common_plant, arm_targets
                common_plant(rows)
                for c in rows:
                    arm_targets(c)
        with TemporaryDirectory(dir=kit) as tmp:
            proof = ScreenedSim(top.parent.parent, ref).preflight(plan, Path(tmp))
            require(proof["gpu_uuid"] == ref["gpu_uuid"], "changed worker binding")
        store(authfile, auth)
    else:
        require(read(authfile) == auth and trial in ctl["allowed"], "missing dispatch authority")
        acquire(ROOT, ref, plan, auth, 8, dict(experiment=trial, training=True, promote=False))


def trial_args(kit, spec, tag, group):
    trial = spec["stem"]+"-"+tag+"-"+group
    require(trial in spec["allowed"], "unexpected resource name")
    return trial, top_of(kit)/trial


def worker_call(kit, trial, how):
    call = [sys.executable, "-Bu", str(FILE), how, str(kit), trial]
    return subprocess.run(call, cwd=top_of(kit)/trial, check=True,
                          pass_fds=(8,) if how == "collect" else ())


def preflight(kit, spec, files, tag, group, rows):
    trial, work = trial_args(kit, spec, tag, group)
    clone(kit, trial, files)
    digest = store(work/"plans/d2.json", rows)
    store(work/"plans/entry.json", dict(tag=tag, group=group, plan=digest))
    worker_call(kit, trial, "check")
    print("registered", trial, len(rows), flush=True)
    return trial


def physical(kit, trial, *, driver=FILE, training=True):
    require(os.path.samefile(8, top_of(kit)/f"go2-gen2-gpu{os.environ['GO2_BOARD']}.lock"),
            "unreserved device")
    if int(os.environ["GO2_UNTIL"])-time.time() <= 2490:
        raise TimeoutError("no time for another acquisition")
    require(shutil.disk_usage(kit).free > 16*2**30, "storage reserve")
    # Never convert a bench failure into another physical acquisition. The next
    # invocation can replay accepted sibling receipts using their original IDs.
    run = top_of(kit)/("jobs-"+trial)/"optimized"
    require(not run.parent.exists(), "refusing duplicate bench launch")
    log = kit/(trial+".log")
    print(time.strftime("%FT%T%z"), "dispatch", trial, flush=True)
    with log.open("xb") as out:
        subprocess.run([sys.executable, "-Bu", str(driver), "collect", str(kit), trial],
                       cwd=top_of(kit)/trial, pass_fds=(8,), stdout=out,
                       stderr=subprocess.STDOUT, check=True)
    return record(kit, trial, training=training)


def record(kit, trial, *, training=True, authority=None):
    top = top_of(kit)
    job = top/("jobs-"+trial)
    run = job/"optimized"
    state = read(job/"state.json")
    paths = [run/"manifest.json", run/"work/trials/receipt.json", top/trial/"plans/d2.json",
             run/"work/trials/engine.json", (authority or kit)/(trial+".auth.json")]
    if training:
        paths.append(run/"work/trials/effective.json")
    require(state["verified"]["manifest"] == pin(paths[0])
            and state["verified"]["result"] == pin(paths[1])
            and state["gpu"] == os.environ["GO2_UUID"], "unverified results")
    manifest = read(paths[0])
    require(manifest["complete"] and manifest["accepted"]
            and manifest["inputs"]["cases"]["."]["sha256"] == pin(paths[2])
            and manifest["executor"]["gpu_uuid"] == state["gpu"], "invalid bench result")
    receipt = read(paths[1])
    folder = paths[1].parent
    require(receipt["accepted"] and receipt["files"], "empty acquisition")
    for name, value in receipt["files"].items():
        require(Path(name).name == name and pin(folder/"results"/name) == value,
                "invalid signed trajectory")
    marks(kit/(trial+".capture.ok"), paths)
    print("verified", trial, round(state["finished"]-state["started"], 2), flush=True)
    return folder


def recover_nominal(kit, spec, tag, rows):
    """Keep a finished nominal branch if only its random mate failed to boot."""
    old = kit.parent/spec["reuse_nominal"]
    require(old.parent == kit.parent and old.name.startswith("v2-") and not old.is_symlink(),
            "invalid nominal source")
    receipt = kit.parent/"v2-deadline968"/old.name
    request = read(receipt/"job.json")
    require(request["kit"] == old.name and read(receipt/"result.json")["state"] == "failed",
            "nominal source must be a closed, incomplete pair")
    checked(old, "files.sha256", request["pin"])
    checked(old, "preflight.ok")
    cfg = read(old/"registration.json")
    require(spec["update"] == cfg["update"] == 0 and cfg["seed"] == spec["seed"]
            and cfg["board"] == spec["board"] and tag == "nom"+str(spec["seed"]),
            "different update, GPU or seed")
    trial, directory = trial_args(old, cfg, tag, "all")
    require(read(directory/"plans/d2.json") == rows == read(old/(tag+".json")),
            "different nominal clock or actor")
    old_modules = read(old/"modules.json")
    new_modules = read(kit/"modules.json")
    name = "go2_gen2_deadline_contract.py"
    require({n for n in old_modules.keys() | new_modules.keys()
             if old_modules.get(n) != new_modules.get(n)} == {name}, "changed nominal sources")
    original = directory/RESEARCH/name
    corrected = kit.parent/spec["core"]/"worker"/name
    require(pin(original) == old_modules[name] and pin(corrected) == new_modules[name]
            and original.read_bytes().replace(b"from ..support.go2_gen2_criteria import criteria",
                    b"from .go2_gen2_criteria import criteria") == corrected.read_bytes()
            and all("gen2_surface" not in r and "gen2_impacts" not in r for r in rows),
            "not the isolated package lookup repair")
    checked(old, trial+".capture.ok")
    folder = record(kit, trial, authority=old)
    return trial, folder


def run(kit, *, prepare_only=False):
    spec, core, manifest, files, bindings = prepare(kit)
    import go2_gen2_deadline_split as split
    import go2_gen2_deadline_audit as audit
    seed, u = spec["seed"], spec["update"]
    plans = {tag: read(kit/f"{tag}.json") for tag in bindings}
    all_trials = {tag: [] for tag in bindings}
    recovered = {}
    for tag, b in bindings.items():
        cases = plans[tag]
        if spec.get("reuse_nominal") and tag.startswith("nom"):
            trial, folder = recover_nominal(kit, spec, tag, cases)
            all_trials[tag].append(trial)
            recovered[trial] = folder
            continue
        groups = split.groups(cases) if b["split"] else {"all": cases}
        for group, rows in groups.items():
            all_trials[tag].append(preflight(kit, spec, files, tag, group, rows))
    before = [kit/"files.sha256", kit/"modules.json", kit/"bindings.json", core/"stage.sha256"]
    before += [Path(b["parent"]) for b in bindings.values()]
    before += [kit/(tag+".json") for tag in bindings]
    before += list(sorted(kit.glob("*.auth.json")))
    marks(kit/"preflight.ok", before)
    if prepare_only:
        print("preflight only", flush=True)
        return
    checked(kit, "preflight.ok")
    require(1 <= spec["concurrency"] <= 4, "out of bounds")
    require(int(subprocess.check_output(["nvidia-smi", "-i", os.environ["GO2_UUID"],
                "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)) >
            5000*spec["concurrency"], "insufficient memory")
    fcntl.flock(8, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Submit the longest nominal job first, so the short terrain jobs can
    # bookend it. A single assembly is never split across event clocks.
    ordered = [t for tag in reversed(bindings) for t in all_trials[tag]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=spec["concurrency"]) as pool:
        futures = {t: pool.submit(physical, kit, t) for t in ordered if t not in recovered}
        folders = {tag: [recovered[t] if t in recovered else futures[t].result()
                         for t in seq] for tag, seq in all_trials.items()}
    checked(kit, "preflight.ok")
    actors, proofs = {}, [kit/"preflight.ok"]
    for tag, b in bindings.items():
        original, parent = plans[tag], Path(b["parent"])
        if b["split"]:
            for k in range(9):
                extra = split.reserve(original, folders[tag])
                if not extra:
                    break
                require(k < 8, "insufficient reserve")
                trial = preflight(kit, spec, files, tag, f"r{k}", extra)
                folders[tag].append(physical(kit, trial))
                all_trials[tag].append(trial)
            output = kit/("update-"+tag)
            split.aggregate(original, parent, folders[tag], output)
            score = split.replay(original, parent, folders[tag], output)
            child = output/score["child"]
            value = score["to_sha256"]
            proofs.extend([output/"receipt.json", output/(tag+".json")])
        else:
            trials, = folders[tag]
            score = audit.replay(trials, kit/(tag+".json"), parent)
            child = trials/"results"/f"{tag}-v{u+11}.npz"
            value = score["after"]
        require(score["update_reproduced"] and score["branch"] == tag and score["steps"] == b["planned"]
                and score["generation"] == u+11 and pin(child) == value,
                "incomplete or non-reproducible update")
        # Stable parent names even if split and standalone outputs differ.
        store(kit/f"{tag}.replay.json", score)
        actors[tag] = dict(path=str(child), pin=value, parent=b["pin"], steps=score["steps"],
                           trials=all_trials[tag])
        proofs.extend([child, kit/f"{tag}.replay.json"])
        print("replayed", tag, u, score["steps"], value, flush=True)
    require(len({a["steps"] for a in actors.values()}) == 1, "unpaired budget")
    store(kit/"paired.json", dict(seed=seed, update=u, actors=actors, study_only=True, promote=False))
    proofs.extend(sorted(kit.glob("*.capture.ok")))
    marks(kit/"review.ok", [*proofs, kit/"paired.json"])
    checked(kit, "review.ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "collect", "preflight", "run"))
    parser.add_argument("kit", type=Path)
    parser.add_argument("trial", nargs="?")
    args = parser.parse_args()
    kit = args.kit.resolve(strict=True)
    if args.action in ("check", "collect"):
        capture(kit, args.trial, args.action == "check")
    else:
        run(kit, prepare_only=args.action == "preflight")


if __name__ == "__main__":
    main()
