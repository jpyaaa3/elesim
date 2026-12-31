"""Acquire a committed public screen with only frozen policies on a leased GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import go2_gen2_deadline_fit as fit
else:
    import go2_gen2_deadline_fit as fit


DRIVER = Path(__file__).resolve()
SCREEN = "c1108aba317ecd2db0751b9b80f28ccd89fb0e6fd1bc43c5c9cdfaaf28b99f15"
LEAD_STUDIES = ("lead-plus", "lead-minus")
COMPRESS_STUDIES = ("compress-plus", "compress-minus")
RETENTION_STUDIES = ("retention-plus", "retention-minus")
ONSET_STUDIES = ("onset-flat",)
RECEIVE_STUDIES = ("receive-down", "receive-up")
PICK_STUDIES = ("lateral-pick",)
MOMENT_STUDIES = ("moment-damp", "moment-reverse")
SIGNED_SERIES = {"1216": LEAD_STUDIES, "1218": COMPRESS_STUDIES,
                 "1225": RETENTION_STUDIES, "1227": ONSET_STUDIES,
                 "1231": RECEIVE_STUDIES, "1232": PICK_STUDIES,
                 "1233": MOMENT_STUDIES}
SIGNED_STUDIES = tuple(s for pair in SIGNED_SERIES.values() for s in pair)
REHOST_PREFIXES = tuple("v2-control"+series for series in ("1206", "1211", *SIGNED_SERIES))


def admission(kit):
    fit.checked(kit, "files.sha256")
    cfg = fit.read(kit/"registration.json")
    fit.require(cfg["board"] == int(os.environ["GO2_BOARD"]), "wrong GPU")
    folder = kit.parent/cfg["core"]
    fit.checked(folder, "stage.sha256", cfg["source"])
    source = folder/cfg["tag"]
    fit.require(fit.pin(source/"role.json") == cfg["role"], "unregistered role")
    role = fit.read(source/"role.json")
    fit.require(role["registration"] == SCREEN and role["pins"]["split"] == "screen",
                "only public screens are eligible")
    return cfg, role, source


def register_inputs(rows, seed):
    weights = {}
    for row in rows:
        actor = row["robust"]
        src = Path(actor["path"])
        fit.require(row["split"] == "screen" and src.is_absolute() and fit.pin(src) == actor["sha256"],
                    "changed actor or exposed split")
        fit.require(src.name.startswith((f"dr{seed}-v", f"nom{seed}-v")), "wrong actor seed")
        weights[src.stem.replace("-", "_")] = str(src)
    fit.require(1 <= len(weights) <= 4, "invalid actor count")
    return weights


def collect(kit, name, dry):
    _collect(kit, name, dry, *admission(kit))


def rehosted(kit, cfg):
    return (kit.name.startswith(REHOST_PREFIXES)
            or cfg.get("study") in ("settle-span", *SIGNED_STUDIES))


def _collect(kit, name, dry, cfg, role, source):
    if rehosted(kit, cfg):
        # Launched by the staged driver, with the trial clone on PYTHONPATH.
        if __package__:
            from . import go2_gen2_deadline_rehost as dispatch
            from .go2_gen2_deadline_migration import authorized
        else:
            import go2_gen2_deadline_rehost as dispatch
            from go2_gen2_deadline_migration import authorized
        authorized(kit, cfg, role)
    else:
        from workbench.research.support import go2_gen2_stage_two_dispatch as dispatch
    ROOT, IMAGE = dispatch.ROOT, dispatch.IMAGE
    ref, inputs, physical = fit.installation(kit, name)
    panel = cfg["groups"][name]
    plan_file = ROOT/"plans/d2.json"
    fit.require(fit.pin(plan_file) == fit.pin(source/"plans"/(panel+".json"))
                and fit.pin(plan_file) in role["pins"]["panels"], "unregistered screen")
    rows = fit.read(plan_file)
    weights = register_inputs(rows, cfg["seed"])
    physical.update({k:dispatch.inventory(Path(v)) for k,v in weights.items()})
    auth = dict(gpu_uuid=ref["gpu_uuid"], image=IMAGE, trial=name, role=cfg["role"],
                screen="supportempty03", screen_bundle=dispatch.digest([physical, ref["gpu_uuid"], IMAGE]),
                parents=weights, cases=fit.pin(plan_file))
    plan = dispatch.batch_plan(ROOT, weights, rows, auth)
    saved = kit/(name+".auth.json")
    if dry:
        sys.path.insert(0, inputs["research"])
        from go2_gen2_phase_worker import common_plant, arm_targets
        from go2_gen2_deadline import Actor
        common_plant(rows)
        for row in rows:
            arm_targets(row)
            if row["robust"].get("deadline"):
                Actor(row["robust"])
        with TemporaryDirectory(dir=kit) as tmp:
            proof = dispatch.ScreenedSim(ROOT.parent.parent.parent, ref).preflight(plan, Path(tmp))
            fit.require(proof["gpu_uuid"] == ref["gpu_uuid"], "changed board")
        fit.store(saved, auth)
    else:
        fit.checked(kit, "preflight.ok")
        fit.require(fit.read(saved) == auth, "different launch identity")
        dispatch.acquire(ROOT, ref, plan, auth, 8, dict(experiment=name, training=False, promote=False))


def run(kit, dry):
    cfg, role, source = admission(kit)
    groups = cfg["groups"]
    fit.require(1 <= len(groups) <= 2 and len(set(groups.values())) == len(groups)
                and set(groups.values()) <= {"pulse","restart"}, "bad panel composition")
    _run(kit, dry, cfg, role, source, DRIVER)


def _run(kit, dry, cfg, role, source, driver):
    """Acquire the cohorts validated by the owning study's admission routine."""
    files = {}
    for key, expected in role["modules"].items():
        path = source/"worker"/key
        fit.require(path.name == key and fit.pin(path) == expected, "changed worker")
        files[key] = path
    if rehosted(kit, cfg):
        from .go2_gen2_deadline_migration import authorized, ENGINE_FILE
        authorized(kit, cfg, role)
        files["go2_gen2_engine.py"] = ENGINE_FILE
    fit.store(kit/"modules.json", {k:fit.pin(path) for k,path in files.items()})
    paths = [kit/"files.sha256", kit/"modules.json", source/"role.json", source.parent/"stage.sha256"]
    groups = cfg["groups"]
    for name, panel in groups.items():
        root = fit.clone(kit, name, files)
        plan = root/"plans/d2.json"
        os.link(source/"plans"/(panel+".json"), plan)
        subprocess.run([sys.executable, "-Bu", str(driver), "check", str(kit), name],
                       cwd=root, check=True)
        paths.extend([plan, kit/(name+".auth.json")])
        print("ready", name, len(fit.read(plan)), flush=True)
    fit.marks(kit/"preflight.ok", paths)
    if dry:
        return
    free = subprocess.check_output(["nvidia-smi","-i",os.environ["GO2_UUID"],
                                    "--query-gpu=memory.free","--format=csv,noheader,nounits"])
    fit.require(int(free) > len(groups)*5000, "insufficient free memory")
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        tasks = {n:pool.submit(fit.physical, kit, n, driver=driver, training=False) for n in groups}
        reports = {n:f.result() for n,f in tasks.items()}
    fit.checked(kit, "preflight.ok")
    evidence = {}
    for name, folder in reports.items():
        rows = fit.read(fit.top_of(kit)/name/"plans/d2.json")
        receipt = fit.read(folder/"receipt.json")["files"]
        fit.require(set(receipt) == {r["name"]+".npz" for r in rows}, "missing physical trace")
        evidence[name] = dict(folder=str(folder), count=len(receipt), receipt=fit.pin(folder/"receipt.json"))
        paths.append(kit/(name+".capture.ok"))
    fit.store(kit/"collected.json", dict(acquired=evidence, promote=False, scored=False))
    fit.marks(kit/"review.ok", [*paths, kit/"preflight.ok", kit/"collected.json"])
    fit.checked(kit, "review.ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "collect", "preflight", "run"))
    parser.add_argument("kit", type=Path)
    parser.add_argument("trial", nargs="?")
    args = parser.parse_args()
    kit = args.kit.resolve(strict=True)
    if args.action in ("check","collect"):
        collect(kit, args.trial, args.action == "check")
    else:
        run(kit, args.action == "preflight")


if __name__ == "__main__":
    main()
