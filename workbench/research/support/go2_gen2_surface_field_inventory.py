"""Bind the development worker to the selected public v9 plant and v15 actors.

Only the trial hooks, carried-load validation and field receipts change.
The six checkpoint files, Sim inputs, image and original GPU form the same
physical bundle that dispatch verifies again immediately before acquisition.
"""
from pathlib import Path

from ..analysis.go2_robust_acceptance_registry import (
    ID, SHA256, checked_path, digest, fingerprint, read, require)
from ..experiments.go2_gen2_surface_field_roles import FIELD_RECEIPT, _JOBS
from ..experiments.go2_gen2_surface_roles import _digest
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, PATHS, inventory
from .go2_gen2_surface_evidence import TRIAL, specimen, worker_inputs
from .go2_gen2_surface_field_source import CONTROLLERS, FIELD, STUDIES
from .go2_gen2_surface_public import PARENTS, RECORD, V9, actors


RECEIPT = FIELD_RECEIPT.name
CARRY = "go2_gen2_carry.py"
# The worker does not import the planner, the registration builder or the scorer.
SOURCES = {
    CARRY: "d31f79d92f9fd3706b2fc4e3251c1eed6ef283cfc7f3042778ac237f6ff53877",
    "go2_gen2_grip_sweep.py": "f3e3deb52a606b63809d701a479375039907c52729dee60e60a4bc91a732127c",
    "go2_gen2_surface_field_roles.py": "2bb64c21f220b0cb880a887343829ed9ba12b3a643c505c87aebb7a93735398b",
    "go2_gen2_surface_field_path.py": "07198c206797d6b10fd02e5a4472871ed8371caf7203b7189f88d429f16a7675",
}
_RAIL_SOURCES = {
    **SOURCES,
    CARRY: "76543d4abe2fe8ff1ce9eb2992d4d18e12083cf4bb34559b00f145955d45f281",
    "go2_gen2_grip_sweep.py": "137ccb11c435dbb32e7c81ce954a520010e349ffb357d4cb9769f24fd74ec17c",
    "go2_gen2_surface_field_path.py": "ed87daf02d45871b6a649390a4bb186707006918948c340288faad73bbc9e9b2",
}


def _check_inputs(reference, active, tag, actor_receipt, receipt_sha256):
    require(set(active) == set(reference) == set(PATHS), "different field input families")
    for group, original in reference.items():
        if group != "research":
            require(active[group] == original, "changed physical field input "+group)
    old, new = reference["research"], active["research"]
    script = FIELD["trial.py" if tag.startswith("level") else "plain.py"]
    # Recheck a historical worker as a complete set. Never mix individual
    # scripts from the archived and four-axis versions.
    sources = _RAIL_SOURCES if new.get(CARRY, {}).get("sha256") == _RAIL_SOURCES[CARRY] else SOURCES
    expected = {**sources, TRIAL: script, RECORD: actor_receipt, RECEIPT: receipt_sha256}
    require(set(old).intersection(expected) == {TRIAL, CARRY}
            and {"go2_gen2_run.py", "go2_gen2_surface_roles.py", "go2_gen2_surface_rail.py",
                 "go2_gen2_physics.py", "go2_gen2_pitch_support.py"} <= old.keys()
            and set(new) == set(old) | set(expected)
            and {k for k in old if old[k] != new[k]} == {TRIAL, CARRY}
            and all(new[k]["sha256"] == pin for k, pin in expected.items()),
            "changed isolated field controller or receipts")


def _receipt(folder, registration_sha256, receipt_sha256, weights):
    record = read(checked_path(folder, RECEIPT, receipt_sha256))
    require(isinstance(record, dict) and set(record) == {
        "stage", "version", "registration_sha256", "weights_sha256", "panels"}
        and type(record["stage"]) is int and record["stage"] == 3
        and type(record["version"]) is int and record["version"] == 15
        and record["registration_sha256"] == registration_sha256
        and record["weights_sha256"] == _digest(weights), "different field registration or weights")
    panels = record["panels"]
    require(isinstance(panels, dict) and panels.keys() == _JOBS.keys()
            and all(isinstance(v, str) and SHA256.fullmatch(v) for v in panels.values())
            and len(set(panels.values())) == len(_JOBS), "incomplete field panel receipt")


def device(root, tag, worker, *, registration_sha256, receipt_sha256):
    """Return the paired actor paths and the dispatch proof for one worker."""
    root, worker = Path(root), Path(worker)
    require(isinstance(tag, str) and tag in CONTROLLERS
            and all(isinstance(v, str) and SHA256.fullmatch(v)
                    for v in (registration_sha256, receipt_sha256)), "invalid field identity")
    require(worker.is_dir() and not worker.is_symlink(), "invalid field worker directory")
    folder = worker/PATHS["research"]
    require(folder.resolve() == worker.resolve()/PATHS["research"], "indirect field worker source")
    paths = actors(root, tag)
    reference, prior = specimen(root, tag)
    gpu = prior["gpu_uuid"]
    require(gpu in GPUS and ID.fullmatch(prior["screen"]), "unknown public field device")
    active = worker_inputs(worker)
    certificate = root/(STUDIES[tag].certificate if tag in STUDIES else "v2-cert271")/RECORD
    _check_inputs(reference, active, tag, fingerprint(certificate), receipt_sha256)

    # Use the public actor receipt's DR keys for v9, and prev keys on dispatch.
    report = read(certificate)
    previous = {"prev"+k[2:]: v for k, v in PARENTS.items()}
    require(report["parents"] == PARENTS and report["version"] == 15
            and set(report["weights"]) == set(V9)
            and set(paths) == set(V9) | set(previous), "different field actor set")
    files = {tag: inventory(Path(path)) for tag, path in paths.items()}
    weights = {tag: entries["."]["sha256"] for tag, entries in files.items()}
    require(weights == {**report["weights"], **previous}, "changed field checkpoint")
    _receipt(folder, registration_sha256, receipt_sha256, weights)
    bundle = digest([{**active, **files}, gpu, IMAGE])
    return paths, dict(screen=prior["screen"], gpu_uuid=gpu, screen_bundle=bundle, weights=weights,
                       controller=tag, registration_sha256=registration_sha256,
                       receipt_sha256=receipt_sha256)
