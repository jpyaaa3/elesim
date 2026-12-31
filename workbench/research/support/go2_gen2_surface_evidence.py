"""Bind the loaded training controller to measured public v9 comparisons.

This is evidence of actuator and payload delivery only. Neither the practice
trajectories nor the public actor comparisons count as development scores.
"""
from dataclasses import dataclass
from pathlib import Path

from ..analysis.go2_gen2_support_choice import choose
from ..analysis.go2_robust_acceptance_registry import (
    checked_path, digest as bundle_id, fingerprint, read, require)
from ..experiments.go2_gen2_surface_roles import KEYS, V9
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE, PATHS, inventory
from .go2_gen2_surface_admission import FIELD_BRAKES, _finished, _receipt
from .go2_gen2_surface_transport import LOADS


PUBLIC = "21584cb06e608242c85f4c16098228e9fcbbe06fc85e4798e3623a6e9ec2b9fd"
BUFFER = "b0094b00a45c64eb18507c2708cc06b6dfd559bd10a66fad1e38a234f5573bb7"
DELIVERY = "5a464a9f60ffc2b3c1d0a1308092fdefd975f3e833299e69396e012968841d6f"


@dataclass(frozen=True)
class LoadedStudy:
    field: str
    tag: str
    carry: str
    capture_pin: str
    delivery: str
    delivery_pin: str


BUFFER_STUDY = LoadedStudy("buffer370", "toe370", "carry376", BUFFER, "v2-delivery382", DELIVERY)
JOINT_STUDY = LoadedStudy(
    "joint413", "toe413", "carry418",
    "4777eaafc1d95c4c8c2da725d3e4ea63a76480ec63e18c3999c21676dbb19da2", "v2-delivery423",
    "cfeaf90a53fe6dbb03b8796859c3574fba49e679391dc40c30502bb46b0b3450")
LOADED = {s.field: s for s in (BUFFER_STUDY, JOINT_STUDY)}
BY_TAG = {s.tag: s for s in LOADED.values()}


TRIAL = "go2_compound_trial.py"
# Exact v9 workers with the public-only guard replaced by the signed v11–14
# input contract. Every feedback and write instruction is identical.
TRAINING = {
    False: "9f6413871686c4d6f7a618710a699270759ece93f516a67fd180e8ef47d9a056",
    True: "f1a8913cacba148d0d7a3253361b632ff98806a4ae822a70dac24938b3ddd7bc",
}


def worker_inputs(worker):
    return {k: inventory((worker/v).resolve()) for k, v in PATHS.items()}


def check_worker(public, training, pitch):
    """The training branch cannot quietly replace the qualified leg controller."""
    require(type(pitch) is bool and set(public) == set(training) == set(PATHS),
            "unknown surface inputs")
    for part, files in public.items():
        if part != "research":
            require(training[part] == files, "different surface plant "+part)
            continue
        acquired = training[part]
        require(set(files) == set(acquired)
                and {k for k in files if files[k] != acquired[k]} == {TRIAL}
                and acquired[TRIAL]["sha256"] == TRAINING[pitch],
                "changed surface feedback or training guard")


def specimen(root, tag, index=0):
    """Check the original device, actor set, plant and all support source files."""
    require(type(index) is int and index in range(4), "unknown public panel")
    if tag in BY_TAG:
        return _buffer_specimen(root, index, BY_TAG[tag])
    folder = root/"v2-role265"
    require(tag in {s+"259"+f for s in ("reach", "toe", "level") for f in "fs"}, "unknown reference")
    stamps = _receipt(folder, "preflight.ok", pin=PUBLIC)
    device = read(checked_path(folder, tag+".json", stamps[tag+".json"]))
    worker = root/f"v9probe264{tag}{index}"
    require(device["weights"] == V9 and not worker.is_symlink(), "different surface parents")
    physical = worker_inputs(worker)
    _check_bundle(root, physical, device)
    return physical, device


def _check_bundle(root, physical, device):
    parents = {}
    for key, pin in V9.items():
        name = f"jobs-upper112-edge-{key}/optimized/work/trials/results/{key}-v9.npz"
        parents[key] = inventory(checked_path(root, name, pin))
    require(bundle_id([{**physical, **parents}, device["gpu_uuid"], IMAGE]) == device["screen_bundle"],
            "different public controller")


def _buffer_specimen(root, index, study=BUFFER_STUDY):
    # Only branch a uses the unmodified learning actor. The yaw window in b
    # was built for deterministic diagnosis and cannot receive training noise.
    folder = root/("v2-"+study.carry)
    pins = _receipt(folder, "preflight.ok", pin=study.capture_pin)
    name = f"{study.carry}a{index}"
    original, _ = specimen(root, "toe259f", index)
    brake = FIELD_BRAKES[study.field]
    file = "go2_repair_finish.py"
    path = checked_path(root, brake.source+"/workbench/research/experiments/"+file, brake.sha256)
    expected = dict(original["research"])
    require(file in expected and TRIAL in expected, "missing reference controller")
    expected[file] = dict(bytes=path.stat().st_size, sha256=brake.sha256)
    physical = worker_inputs(root/name)
    device = read(checked_path(folder, name+".json", pins[name+".json"]))
    require(physical == dict(original, research=expected) and not (root/name).is_symlink()
            and device["weights"] == V9 and GPUS.get(device["gpu_uuid"]) == 1
            and device["screen"] == "bow223tip", "different buffer actor, brake or plant")
    _check_bundle(root, physical, device)
    return physical, device


def _roles(records, names, mode, mass):
    """Require matched physically observable treatments. Retain policy failures."""
    labels = {"base", *V9, "off226101", "off226102"}
    require(set(records) == labels and len(names) == len(KEYS)
            and all(set(group) == names for group in records.values()),
            "missing paired surface roles")
    totals = {}
    for role, group in records.items():
        passed = exposed = faults = 0
        for key, row in group.items():
            base = records["base"][key]
            require(all(row[k] == base[k] for k in ("initial_hash", "environment_hash", "command_hash"))
                    and row["criteria_version"] == 2 and row["profile"] == "random"
                    and row["solver_free"] is row["independent"] is True,
                    "different surface execution")
            m = row["transport"]
            g = m["ground"]
            servo = m["servo"]
            require(m["mode"] == mode and abs(m["load_kg"]-mass) < 1.e-7
                    and servo["torque_ticks"] + servo["position_ticks"] == row["ticks"] == g["ticks"]
                    and servo["max_error_Nm"] <= 2.e-5
                    and type(row["reached"]) is bool and row["reached"] is m["bounded"]
                    and row["reached"] is (m["held_bounded"] and g["complete"] and g["reached"])
                    and row["passed"] is (row["status"] == "PASS" and row["reached"]),
                    "unsupported surface delivery")
            if role == "base" or role.startswith("off"):
                require(servo["residual_torque_ticks"] == servo["residual_position_ticks"] == 0
                        and all(row[k] == base[k] for k in ("status", "fault", "passed", "ticks", "reached")),
                        "actor ablation changed reference motion")
            if row["reached"]:
                require(m["arm"]["readback_confirmed"] and m["geometry"]["bounded"]
                        and m["rates"]["complete"] and not row["fault"], "missing rail measurement")
            passed += row["passed"]
            exposed += row["reached"]
            faults += bool(row["fault"])
        require(exposed > 0, "no verified delivery for "+role)
        totals[role] = dict(passed=passed, exposed=exposed, faults=faults)
    return totals


def buffer_delivery(root: Path, field="buffer370"):
    """Independently remeasure all four fixed panels. No stage or training approval."""
    from ..analysis.go2_gen2_surface_role_audit import audit
    require(field in LOADED, "unknown loaded replay")
    return _buffer_records(root, audit, LOADED[field])


def _buffer_records(root, audit, study):
    folder = root/("v2-"+study.carry)
    _finished(folder)
    verified = _receipt(folder, "review.ok")
    require(set(verified) == {"preflight.ok", *(f"panel{i}.ok" for i in range(4))}
            and verified["preflight.ok"] == study.capture_pin, "incomplete buffer comparison")
    parents = {}
    for role, pin in V9.items():
        file = f"jobs-upper112-edge-{role}/optimized/work/trials/results/{role}-v9.npz"
        parents[role] = str(checked_path(root, file, pin))
    observations = []
    reference = None
    for i, (mode, mass) in enumerate(LOADS):
        physical, device = specimen(root, study.tag, i)
        if reference is None:
            reference = physical, device
        require(reference == (physical, device), "inconsistent buffer panels")
        name = f"{study.carry}a{i}"
        pins = _receipt(folder, f"panel{i}.ok", pin=verified[f"panel{i}.ok"])
        prefix = f"jobs-{name}/"
        for item in ("transport.json", "optimized/manifest.json", "optimized/work/trials/receipt.json"):
            require("../"+prefix+item in pins, "missing physical receipt")
        original = read(root/prefix/"transport.json")
        if audit is not None:
            replay = audit(root, name, i, device, parents, version=9, pitch_feedback=False)
            require(bundle_id(replay) == bundle_id(original), "different buffer delivery on replay")
        require(original["analysis_only"] is original["public_only"] is True
                and original["promote"] is original["training"] is False and original["panel"] == i
                and original["version"] == 9 and original["weights"] == V9 and original["trial"] == name
                and original["bundle"] == device["screen_bundle"]
                and original["plan"] == fingerprint(root/name/"plans/d2.json"),
                "wrong buffer observation")
        names = {f"surface3-carry-{i}-{key}" for key in KEYS}
        observations.append(_roles(original["records"]["friction_load_arm"], names, mode, mass))
    return dict(field=study.field, tag=study.tag, pitch_feedback=False, device=device,
                public_review=fingerprint(folder/"review.ok"), source=bundle_id(physical),
                observations=observations, training=False, promote=False)


def support(root: Path, field: str):
    """Rebuild the immutable public proof before the continuation can start."""
    require(field in FIELD_BRAKES, "unknown brake")
    if field in LOADED:
        study = LOADED[field]
        folder = root/study.delivery
        _finished(folder)
        pins = _receipt(folder, "review.ok")
        require(set(pins) == {"preflight.ok", "delivery.json", f"../v2-{study.carry}/review.ok"}
                and pins["preflight.ok"] == study.delivery_pin, "unverified loaded replay")
        _receipt(folder, "preflight.ok", pin=study.delivery_pin)
        proof = _buffer_records(root, None, study)
        require(proof == read(folder/"delivery.json"), "loaded replay changed")
        return proof
    folder = root/"v2-role265"
    _finished(folder)
    verified = _receipt(folder, "review.ok")
    require(set(verified) == {"selection.ok", "summary.json", *(f"probe{i}.ok" for i in range(4))},
            "incomplete public role study")
    pins = _receipt(folder, "selection.ok", pin=verified["selection.ok"])
    evidence = read(checked_path(folder, "support.json", pins["support.json"]))
    choice = read(checked_path(folder, "choice.json", pins["choice.json"]))
    tag = choice["candidate"]
    require(tag is not None and choice == choose(evidence, field)
            and read(folder/"summary.json")["support"] == tag, "unselected public controller")
    physical, device = specimen(root, tag)
    records = []
    for i, (mode, mass) in enumerate(LOADS):
        name = f"v9probe264{tag}{i}"
        receipt = _receipt(folder, f"probe{i}.ok", pin=verified[f"probe{i}.ok"])
        job = root/("jobs-"+name)
        plan = root/name/"plans/d2.json"
        require(fingerprint(plan) == fingerprint(folder/f"d2{i}.json")
                and receipt[f"../{name}/plans/d2.json"] == fingerprint(plan)
                and receipt[f"../jobs-{name}/transport.json"] == fingerprint(job/"transport.json"),
                "unregistered actor panel")
        result = read(job/"transport.json")
        require(result["analysis_only"] is result["public_only"] is True
                and result["promote"] is result["training"] is False and result["panel"] == i
                and result["version"] == 9 and result["weights"] == V9 and result["trial"] == name
                and result["bundle"] == device["screen_bundle"] and result["plan"] == fingerprint(plan),
                "unverified loaded screen")
        names = {f"surface3-carry-{i}-{key}" for key in KEYS}
        records.append(_roles(result["records"]["friction_load_arm"], names, mode, mass))
    return dict(field=field, tag=tag, pitch_feedback=tag.startswith("level"),
                public_review=fingerprint(folder/"review.ok"), device=device,
                source=bundle_id(physical), observations=records, promote=False)
