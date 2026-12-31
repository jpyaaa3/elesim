"""Independently replay one signed retention batch on the original physical clock.

The caller verifies the historical selection and admission order. This module
binds the selected cases to the worker, checkpoints and raw measurements. It
neither runs a worker nor decides whether another batch may be started.
"""
from pathlib import Path
import re

import numpy as np

from .go2_gen2_credit import compare
from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, verify
from .go2_gen2_stage_two_admission import ACTORS, LABELS, _batch_inputs
from .go2_gen2_stage_two_replay import _measure as static_measure
from .go2_gen2_stage_two_transport import _measure as transport_measure, _reference
from .go2_gen2_surface_field_audit import _stand
from .go2_gen2_surface_keep_servo import verify as verify_servo
from .go2_gen2_surface_probe import baseline
from .go2_gen2_surface_role_audit import _receipt
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, parse, read, require
from ..experiments import go2_gen2_surface_keep_roles as roles
from ..experiments import go2_gen2_surface_roles as public
from ..experiments.go2_gen2_carry import common_plant
from ..support.go2_gen2_criteria import criteria
from ..support.go2_gen2_stage_two_development import scene_id
from ..support.go2_gen2_stage_two_dispatch import GPUS
from ..support.go2_gen2_surface_keep_registration import _worker_record, replay_for


def _plans(root, trial, cases, device, paths):
    replay = replay_for(device["controller"])
    require(isinstance(trial, str) and re.fullmatch("keep3-[0-9]{3}", trial)
            and device["screen"] == replay.screen
            and GPUS.get(device["gpu_uuid"]) == replay.gpu
            and set(paths) == ACTORS
            and device["weights"] == {k: fingerprint(Path(v)) for k, v in paths.items()}
            and len(set(device["weights"].values())) == len(ACTORS), "wrong retention device or actors")
    pin, receipt = device["registration_sha256"], device["receipt_sha256"]
    registry = read(checked_path(root, "registration.json", pin))
    proof = read(checked_path(root, roles.KEEP_RECEIPT.name, receipt))
    checked_path(roles.KEEP_RECEIPT.parent, roles.KEEP_RECEIPT.name, receipt)
    require(registry["controller"] == device["controller"] and registry["weights"] == device["weights"]
            and registry["stage"] == 3 and registry["version"] == 15
            and registry["criteria_version"] == 2 and registry["promote"] is False
            and registry["final_accepted"] is False and proof == _worker_record(registry, pin)
            and trial in registry["plans"], "different retention registration")
    folder = root/trial/"plans"
    public_pin = registry["plans"][trial]
    original = read(checked_path(root, trial+"/plans/public.json", public_pin))
    require(digest(original) == digest(cases) and 1 <= len(cases) <= 8
            and registry["scenes"][trial] == [scene_id(c) for c in cases]
            and len(set(registry["scenes"][trial])) == len(cases), "different retention scenes")
    # The original CPU carry guard knows stage-two weights only. Verify the
    # assembly before role expansion, then authenticate the v15 rows separately.
    require(len({("gen2_carry" in c, c.get("dynamic", False), c.get("settle", 180))
                 for c in cases}) == 1, "mixed retention assemblies")
    if "gen2_carry" in cases[0]:
        common_plant(cases)
    plan = roles.expand(cases, paths, trial=trial)
    roles.check_panel(plan)
    target = folder/"d2.json"
    require(not target.is_symlink() and digest(read(target)) == digest(plan),
            "different expanded retention plan")
    return plan, public_pin, fingerprint(target)


def _physical(source, job, plan, pin, device):
    manifest_pin = fingerprint(job/"manifest.json")
    manifest = verify(job)
    require(read(checked_path(job, "manifest.json", manifest_pin)) == manifest,
            "different acquisition manifest")
    research = manifest["inputs"]["research"]
    certificate = public.V15_RECEIPT
    actor_pin = research[certificate.name]["sha256"]
    checked_path(certificate.parent, certificate.name, actor_pin)
    checked_path(source, replay_for(device["controller"]).study.certificate+"/"+certificate.name, actor_pin)
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(_batch_inputs(manifest, device, pin) == device["screen_bundle"]
            and research[roles.KEEP_RECEIPT.name]["sha256"] == device["receipt_sha256"]
            and fingerprint(STAND_FILE) == manifest["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(job/"work/trials/engine.json").values(),
            "different retention worker, pose or plant")
    _receipt(job, plan, manifest)
    files = {"manifest.json": manifest_pin}
    for name in ("work/trials/receipt.json", "work/trials/engine.json"):
        files[name] = manifest["artifacts"][name]["sha256"]
    raw = {name: entry["sha256"] for name, entry in manifest["artifacts"].items()
           if name.startswith("work/trials/results/")}
    require(set(raw) == {"work/trials/results/"+c["name"]+".npz" for c in plan}
            and len(set(raw.values())) == len(plan), "unregistered or repeated raw retention evidence")
    return {**files, **raw}, actor_pin


def _observe(z, expected, case, role, ref, paths, calibration):
    timing = z["timing"]
    require(role == expected["gen2_screen"] and expected["name"] == role+"-"+case["name"]
            and digest(parse(str(z["case"]))) == digest(dict(expected, boot=True))
            and ("robust_targets" in z) == (role != "base") and parse(str(z["solver_meta"])) == {}
            and timing.shape == (len(z["write"]), 4) and np.isfinite(timing).all()
            and (timing >= 0).all() and not timing[:, 1].any(),
            "different retention role, solver or clock")
    measure = transport_measure if "gen2_carry" in case or case.get("dynamic") else static_measure
    measured = measure(z, case, role, ref, paths, calibration)
    servo = verify_servo(z, case)
    require(servo["torque_ticks"] + servo["position_ticks"] == len(z["write"])
            and servo["max_error_Nm"] <= 2.e-5, "incomplete retention motor evidence")
    if role == "base" or role.startswith("off"):
        require(servo["residual_torque_ticks"] == servo["residual_position_ticks"] == 0,
                "active correction in retention control")
    return dict(measured, servo=servo)


def _scores(cases, records, stand, artifacts):
    # A physical assembly can contain repeated directions and several strata.
    # Keep the original name as the join key across the complete Cartesian set.
    groups = {}
    for c in cases:
        groups.setdefault(c.get("stratum", c["name"].split("-")[0]), set()).add(c["name"])
    require(set(groups) == set(records) and set(stand) == {c["name"] for c in cases}
            and len(stand) == len(cases), "missing retention stratum or case")
    for group, names in groups.items():
        require(set(records[group]) == LABELS and all(set(v) == names for v in records[group].values()),
                "missing retention role or scene")
    scores = {}
    for c in cases:
        name = c["name"]
        group = records[c.get("stratum", name.split("-")[0])]
        require(set(stand[name]) == LABELS, "missing retention Stand measurement")
        scores[name] = {role: group[role][name] for role in sorted(LABELS)}
        for role, row in scores[name].items():
            require(row["sha256"] == artifacts[f"work/trials/results/{role}-{name}.npz"]
                    and row["release"] == c["n"] and row["profile"] == criteria(c).name
                    and row["criteria_version"] == 2 and row["solver_free"] is row["independent"] is True
                    and len(stand[name][role]) == max(0, row["ticks"]-c["n"]),
                    "inconsistent retention result or Stand horizon")
    return scores


def audit(source: Path, root: Path, trial: str, plans: list[dict], device: dict, paths: dict) -> dict:
    """Replay a registered retention assembly. Return evidence, never an approval."""
    source, root = Path(source), Path(root)
    plan, public_pin, pin = _plans(root, trial, plans, device, paths)
    by_role = {c["name"]: c for c in plan}
    job = root/("jobs-"+trial)/"optimized"
    require(not job.parent.is_symlink() and not job.is_symlink(), "indirect retention job")
    artifacts, actor_pin = _physical(source, job, plan, pin, device)
    first = plans[0]
    if "gen2_carry" in first or first.get("dynamic"):
        calibration = _reference(source, first.get("dynamic", False))
    else:
        _, calibration = baseline(source)
    stand = {c["name"]: {} for c in plans}

    def measure(z, case, role, ref):
        flags = stand[case["name"]]
        require(role not in flags, "repeated retention role")
        expected = by_role[role+"-"+case["name"]]
        measured = _observe(z, expected, case, role, ref, paths, calibration)
        # compare independently recalculates Stand on every physical tick.
        flags[role] = _stand(z, case["n"])
        return measured

    result = compare(root, trial, device["weights"], measure, previous=True)
    require(result["plan"] == pin and result["trial"] == trial and result["analysis_only"] is True
            and result["weights"] == device["weights"], "unbound retention comparison")
    scores = _scores(plans, result["records"], stand, artifacts)
    for name, sha in artifacts.items():
        checked_path(job, name, sha)
    checked_path(root, trial+"/plans/public.json", public_pin)
    checked_path(root, trial+"/plans/d2.json", pin)
    checked_path(root, "registration.json", device["registration_sha256"])
    checked_path(root, roles.KEEP_RECEIPT.name, device["receipt_sha256"])
    checked_path(root, public.V15_RECEIPT.name, actor_pin)
    for key, path in paths.items():
        checked_path(Path(path).parent, Path(path).name, device["weights"][key])
    require(fingerprint(public.V15_RECEIPT) == actor_pin and fingerprint(STAND_FILE) == STAND
            and fingerprint(roles.KEEP_RECEIPT) == device["receipt_sha256"],
            "changed retention reference during replay")
    return dict(stage=3, version=15, criteria_version=2, trial=trial, split="retention",
                plan=pin, public_sha256=public_pin, registration_sha256=device["registration_sha256"],
                receipt_sha256=device["receipt_sha256"], actor_receipt_sha256=actor_pin,
                controller=device["controller"], screen=device["screen"], bundle=device["screen_bundle"],
                gpu_uuid=device["gpu_uuid"], weights=device["weights"], artifacts=artifacts,
                scores=scores, summary=result["summary"], stand=stand, training=False,
                analysis_only=True, promote=False, final_accepted=False)
