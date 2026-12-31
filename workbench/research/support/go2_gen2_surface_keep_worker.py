"""Stage a retention worker on the device that ran its stage-two reference."""
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from ..analysis.go2_gen2_stage_two_admission import ACTORS, NATIVE, _batch_inputs
from ..analysis.go2_gen2_surface_exclusions import APPROVAL
from ..analysis.go2_gen2_surface_screen import certified_weights
from ..analysis.go2_robust_acceptance_registry import (
    SHA256, checked_path, digest, fingerprint, read, require,
)
from ..experiments.go2_gen2_surface_roles import _digest
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, PATHS, inventory, verify
from .go2_gen2_surface_admission import (
    BUFFER_PREFLIGHT, JOINT_PREFLIGHT, FIELD_BRAKES, FIELD_REGISTRATION, _replacement_registration, _review,
)
from .go2_gen2_surface_evidence import TRIAL, specimen, worker_inputs
from .go2_gen2_surface_keep_registration import RECEIPT, WIDTH, _worker_record, replay_for
from .go2_gen2_surface_keep_source import CARRY, KEEP_ROLES, sources
from .go2_gen2_surface_public import RECORD, actors


_EXPERIMENTS = Path(__file__).resolve().parents[1]/"experiments"



def _reference(source, replay, manifest):
    """Authenticate the acquisition against the pinned field selection."""
    field = source.with_name("go2-gen2-v2-"+replay.prior)
    require(not field.is_symlink(), "indirect retention reference")
    if replay.admission:
        bank, pins = {"toe370": ("v2-bank372", BUFFER_PREFLIGHT),
                      "toe413": ("v2-bank415", JOINT_PREFLIGHT)}[replay.tag]
        registration = _replacement_registration(source, bank, pins)
        checked_path(field, "registration.json", registration)
        approval, promotion = _review(field, field/"select", source/replay.seal,
                                      manifest["approval_sha256"])
        brake = FIELD_BRAKES[replay.study.brake]
        identity = read(checked_path(source, brake.identity, brake.identity_sha256))
        require(promotion == manifest["promotion_sha256"] and
                all(approval[k] == identity[k] for k in ("gpu_uuid", "screen_bundle", "weights")),
                "different buffer reference")
    else:
        registration = FIELD_REGISTRATION
        approval = read(checked_path(field, "select/approval.json", APPROVAL))
    gpu = approval["gpu_uuid"]
    require(approval["stage"] == approval["criteria_version"] == 2
            and approval["screen"] == replay.screen and GPUS.get(gpu) == replay.gpu
            and approval["registration_sha256"] == registration
            and approval["eligible"] is True and approval["promote"] is False,
            "unapproved retention reference")
    decision = read(checked_path(field, replay.screen+"-decision.json", approval["screen_sha256"]))
    job = "jobs-"+replay.screen
    report = read(checked_path(field, job+"/transport.json", decision["inputs"][replay.screen]))
    require(report["trial"] == replay.screen and report["public_only"] is True and report["promote"] is False
            and decision["weights"] == report["weights"] == approval["weights"],
            "unrelated retention screen")
    run = field/job/"optimized"
    require(not run.is_symlink() and not (run/"manifest.json").is_symlink(),
            "indirect retention reference")
    meta = verify(run)
    require(_batch_inputs(meta, approval, report["plan"]) == approval["screen_bundle"]
            and meta["executor"]["roles"]["sim"]["image_id"] == IMAGE
            and NATIVE in read(run/"work/trials/engine.json").values(),
            "changed retention physical reference")
    return gpu, meta["inputs"]


def _registration(root, trial, weights, replay):
    paths = root/"registration.json", root/RECEIPT
    require(all(p.is_file() and not p.is_symlink() for p in paths), "missing direct retention receipt")
    pin, proof = map(fingerprint, paths)
    manifest, record = map(read, paths)
    panels, plans = manifest["panels"], manifest["plans"]
    require(manifest["stage"] == 3 and manifest["criteria_version"] == 2 and manifest["version"] == 15
            and manifest["controller"] == replay.tag and manifest["weights"] == weights
            and manifest["promote"] is False and manifest["final_accepted"] is False
            and _digest(record) == _digest(_worker_record(manifest, pin))
            and trial in panels and len(panels) <= 1000
            and set(plans) == set(panels) == {f"keep3-{i:03d}" for i in range(len(panels))}
            and all(SHA256.fullmatch(p) for p in (*panels.values(), *plans.values()))
            and len(set(panels.values())) == len(panels), "changed retention registration")
    cases = read(checked_path(root, trial+"/plans/public.json", plans[trial]))
    require(isinstance(cases, list) and 1 <= len(cases) <= WIDTH
            and _digest([_digest(c) for c in cases]) == panels[trial], "different retention panel")
    return dict(registration_sha256=pin, receipt_sha256=proof)


def _prepare(source, temp, files, replay):
    public = source/replay.study.public
    require(public.is_dir() and not public.is_symlink(), "missing public worker")
    for name in ("payload", "workbench"):
        require((public/name).is_dir() and not (public/name).is_symlink(), "indirect public worker")
        shutil.copytree(public/name, temp/name, copy_function=os.link, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    for family, rel in PATHS.items():
        if family != "engine":
            require((temp/rel).resolve() == temp.resolve()/rel, "indirect worker input "+family)
    folder = temp/PATHS["research"]
    for name, raw in files.items():
        # Opening the destination for writes would mutate the public specimen.
        fresh = temp/name
        with fresh.open("xb") as out:
            out.write(raw)
        fresh.replace(folder/name)


def _check_inputs(public, approved, active, files):
    require(set(public) == set(active) == set(PATHS), "different retention input families")
    for family in PATHS.keys() - {"research"}:
        require(active[family] == approved[family]
                and (family == "engine" or active[family] == public[family]),
                "changed physical retention input "+family)
    original = public["research"]
    replacements = {k: dict(bytes=len(data), sha256=sha256(data).hexdigest())
                    for k, data in files.items()}
    require(original.keys() & replacements.keys() == {TRIAL, CARRY}
            and all(original[k] != replacements[k] for k in (TRIAL, CARRY))
            and active["research"] == {**original, **replacements},
            "changed isolated retention controller or receipts")


def _stage(source, root, work):
    jobs = root/("jobs-"+work.name)
    require(not jobs.exists() and not jobs.is_symlink() and set(work.iterdir()) == {work/"plans"}
            and (work/"plans").is_dir() and not (work/"plans").is_symlink()
            and set((work/"plans").iterdir()) == {work/"plans/public.json"},
            "retention worker already staged or captured")
    manifest = read(root/"registration.json")
    replay = replay_for(manifest["controller"])
    public, prior = specimen(source, replay.tag)
    require(GPUS.get(prior["gpu_uuid"]) == replay.study.gpu and prior["screen"] == replay.study.screen,
            "different public controller reference")
    gpu, approved = _reference(source, replay, manifest)
    paths = actors(source, replay.tag)
    actor_files = {k: inventory(Path(v)) for k, v in paths.items()}
    weights = {k: v["."]["sha256"] for k, v in actor_files.items()}
    cert = checked_path(root, RECORD, fingerprint(source/replay.study.certificate/RECORD))
    require(set(weights) == ACTORS and len(set(weights.values())) == len(ACTORS)
            and weights == certified_weights(read(cert)), "different retention actors")
    pins = _registration(root, work.name, weights, replay)
    require(read(checked_path(root, "registration.json", pins["registration_sha256"])) == manifest,
            "changed replay reference")
    files = sources(_EXPERIMENTS, source/replay.study.free, tag=replay.tag)
    require(set(files) == {TRIAL, CARRY, KEEP_ROLES}, "unexpected retention worker sources")
    files[RECORD] = cert.read_bytes()
    files[RECEIPT] = checked_path(root, RECEIPT, pins["receipt_sha256"]).read_bytes()
    # A sibling staging folder resolves the same ../engine-input as the worker.
    with TemporaryDirectory(dir=root, prefix="."+work.name+"-") as stage:
        temp = Path(stage)
        _prepare(source, temp, files, replay)
        active = worker_inputs(temp)
        _check_inputs(public, approved, active, files)
        require(_registration(root, work.name, weights, replay) == pins and cert.read_bytes() == files[RECORD],
                "registration changed during worker staging")
        (temp/"payload").rename(work/"payload")
        try:
            (temp/"workbench").rename(work/"workbench")
        except BaseException:
            (work/"payload").rename(temp/"payload")
            raise
    # Batch schedules live outside PATHS. The bundle must survive every trial.
    bundle = digest([{**active, **actor_files}, gpu, IMAGE])
    return dict(screen=replay.screen, gpu_uuid=gpu, screen_bundle=bundle,
                controller=replay.tag, weights=weights, **pins)


def install(source: Path, root: Path, trial: str) -> dict:
    """Publish one immutable worker and return its retention dispatch proof."""
    source, root = Path(source), Path(root)
    require(isinstance(trial, str) and re.fullmatch(r"keep3-[0-9]{3}", trial)
            and source.parent == root.parent and source != root
            and all(p.is_dir() and not p.is_symlink() for p in (source, root, root/trial)),
            "invalid retention study or trial")
    work = root/trial
    fd = os.open(work, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _stage(source, root, work)
    finally:
        os.close(fd)
