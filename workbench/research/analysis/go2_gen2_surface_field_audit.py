"""Reconstruct one authorized surface batch from physical records.

The registration, previous decision and acquisition manifest are separate
inputs. Do not infer the chosen controller from a motor trace. A successful
replay establishes measurements only, never a right to open the next batch.
"""
from pathlib import Path

import numpy as np

from .go2_gen2_credit import compare
from .go2_gen2_grip_sweep import field_observation
from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, replay, verify
from .go2_gen2_stage_two_admission import GPU_IDS, LABELS, Observation, _batch_inputs
from .go2_gen2_stage_two_transport import _measure, _reference, tracking
from .go2_gen2_stand_trim import check
from .go2_gen2_surface import exposure
from .go2_gen2_surface_free_audit import _observation
from .go2_gen2_surface_probe import baseline
from .go2_gen2_surface_role_audit import _delivery, _receipt
from .go2_gen2_surface_screen import _verify
from .go2_gen2_surface_servo import verify_servo
from .go2_gen2_terminal import replay_trace
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, parse, read, require
from ..experiments.go2_gen2_carry import common_plant
from ..support.go2_gen2_surface_field_registration import batches, registered
from ..support.go2_gen2_surface_field_source import CONTROLLERS
from ..support.go2_gen2_surface_transport import LOADS, STRATUM


def _gripper(z, expected, role, ref, paths, pitch):
    measured = field_observation(expected, z, pitch_feedback=pitch)
    measured["trim"] = check(z, ref)
    measured["tracking"] = tracking(z, expected)
    if not str(z["fault"]):
        measured["damping"] = replay_trace(z, ref)
    if role != "base":
        parent = "dr"+role[3:] if role.startswith("off") else role
        replay(z, Path(paths[parent]), ref["feet"])
    return measured


def _observe(z, expected, case, role, ref, paths, calibration, pitch):
    """Validate the role-expanded row, including the measured arm feedback."""
    costs = z["timing"]
    require(type(pitch) is bool and role == expected["gen2_screen"]
            and expected["name"] == role+"-"+case["name"]
            and expected["scene"] == case["scene"]
            and parse(str(z["case"])) == dict(expected, boot=True)
            and ("robust_targets" in z) == (role != "base")
            and parse(str(z["solver_meta"])) == {}
            and costs.shape == (len(z["write"]), 4) and np.isfinite(costs).all()
            and (costs >= 0).all() and not costs[:, 1].any(),
            "different field role, sensor input or solver invocation")
    if case["stratum"] != STRATUM:
        return _observation(z, expected, case, role, ref, paths, calibration, pitch)
    if case.get("gen2_grip_sweep") is True:
        return _gripper(z, expected, role, ref, paths, pitch)
    # H geometry recomputes commanded_path. It must see the signed actor row
    # rather than the unexpanded drive where role authorization is absent.
    ground = exposure(z, expected)
    measured = _measure(z, expected, role, ref, paths, calibration)
    measured["servo"] = verify_servo(z, pitch_feedback=pitch)
    return _delivery(measured, ground)


def _assembly(batch, plan):
    if batch.stratum != STRATUM:
        require(not any("gen2_carry" in c or "gen2_grip_sweep" in c for c in plan),
                "loaded model in unloaded field")
        return None
    model = common_plant(plan)["expected"]
    mode, mass = LOADS[batch.index]
    require(model["mode"] == mode and model["payload"]["mass_kg"] == mass
            and all((c.get("gen2_grip_sweep") is True) == (mode == "G") for c in plan),
            "wrong loaded field assembly")
    return mode


def _physical(job, device, plan, pin):
    manifest = verify(job)
    bundle = _batch_inputs(manifest, device, pin)
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(bundle == device["screen_bundle"] and device["gpu_uuid"] in GPU_IDS
            and fingerprint(STAND_FILE) == STAND
            and manifest["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(job/"work/trials/engine.json").values(),
            "different field plant, device, Stand or native implementation")
    _receipt(job, plan, manifest)
    return bundle


def _stand(z, release):
    # compare() independently recomputes the Stand flags from each physical
    # record. Keep the entire observed suffix, including a safety abort.
    ready = z["rows"][release+1:, 9]
    require(np.isin(ready, [0, 1]).all(), "invalid measured Stand timeline")
    return tuple(ready.astype(bool).tolist())


def _observations(cases, scores, flags):
    names = {c["name"] for c in cases}
    require(len(names) == len(cases) == 8 and set(scores) == LABELS
            and all(set(s) == names for s in scores.values())
            and set(flags) == {(n, label) for n in names for label in LABELS},
            "incomplete field replay or repeated case")
    seen = set()
    out = []
    for case in cases:
        name = case["name"]
        group = {role: scores[role][name] for role in sorted(scores)}
        stand = {role: flags[name, role] for role in group}
        for role, row in group.items():
            _verify(row, group["base"], case, role)
            require(row["profile"] == "random" and row["criteria_version"] == 2
                    and row["independent"] is row["solver_free"] is True
                    and row["sha256"] not in seen
                    and len(stand[role]) == max(0, row["ticks"]-case["n"]),
                    "repeated or misclassified field evidence")
            seen.add(row["sha256"])
        out.append(Observation(case, group, stand))
    return out


def audit(root, trial, *, source, device, paths, history_pin, authorization):
    """Return the full replay and its gate inputs for a single authorized batch.

    root owns the field runs. source is the independent calibration tree.
    device and paths come from the frozen installation and controller check.
    authorization is the previous independently verified prefix decision.
    """
    root, source = Path(root), Path(source)
    batch = next((b for b in batches() if b.name == trial), None)
    require(batch is not None and device["controller"] in CONTROLLERS,
        "invalid field batch or support controller")
    folder = root/trial
    prior, prior_pin = authorization
    previous = read(checked_path(Path(prior).parent, Path(prior).name, prior_pin))
    require(previous["bundle"] == device["screen_bundle"]
            and previous["gpu_uuid"] == device["gpu_uuid"]
            and previous["controller"] == device["controller"]
            and previous["weights"] == device["weights"]
            and previous["receipt_sha256"] == device["receipt_sha256"],
            "different active field source")
    pin = device["registration_sha256"]
    plan = registered(folder, registration_sha256=pin, history_pin=history_pin,
                      weights=paths, authorization=authorization)
    expanded = {c["name"]: c for c in plan}
    registration = read(checked_path(root, "registration.json", pin))
    cases = read(checked_path(folder, "plans/public.json", registration["plans"][trial]))
    target = folder/"plans/d2.json"
    require(len(expanded) == len(plan) == 72 and not target.is_symlink()
            and digest(read(target)) == digest(plan), "different field execution plan")
    file_pin = fingerprint(target)
    mode = _assembly(batch, plan)
    physical = _physical(root/("jobs-"+trial)/"optimized", device, plan, file_pin)
    if mode is None:
        _, calibration = baseline(source)
    elif mode == "H":
        calibration = _reference(source, True)
    else:
        # G uses independently reconstructed inertials for the gripper plant.
        calibration = None
    flags = {}
    pitch = device["controller"].startswith("level")

    def measure(z, case, role, ref):
        key = (case["name"], role)
        require(key not in flags, "repeated field measurement")
        expected = expanded[role+"-"+case["name"]]
        result = _observe(z, expected, case, role, ref, paths, calibration, pitch)
        flags[key] = _stand(z, case["n"])
        return result

    result = compare(root, trial, device["weights"], measure, previous=True)
    require(result["trial"] == trial and result["plan"] == file_pin
            and set(result["records"]) == {batch.stratum}
            and fingerprint(target) == file_pin
            and fingerprint(folder/"plans/public.json") == registration["plans"][trial]
            and fingerprint(Path(prior)) == prior_pin, "field input changed during replay")
    # compare() collects roles from a set. A fresh scoring process must
    # reproduce the exact report bytes even after a change of hash seed.
    records = result["records"]
    records[batch.stratum] = dict(sorted(records[batch.stratum].items()))
    observations = _observations(cases, records[batch.stratum], flags)
    result.update(stage=3, version=15, criteria_version=2, split=batch.split, stratum=batch.stratum,
                  panel=batch.index, history_sha256=history_pin, registration_sha256=pin,
                  decision_sha256=prior_pin, prior_inputs=previous["inputs"], bundle=physical,
                  receipt_sha256=device["receipt_sha256"], controller=device["controller"],
                  gpu_uuid=device["gpu_uuid"], stand={o.case["name"]: o.stand for o in observations},
                  training=False, public_only=False, promote=False, final_accepted=False)
    return result, observations
