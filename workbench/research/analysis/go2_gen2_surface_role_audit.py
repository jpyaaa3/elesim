"""Audit a public loaded surface panel without opening a development split."""
from pathlib import Path

from .go2_gen2_credit import compare
from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, verify
from .go2_gen2_stage_two_admission import _batch_inputs
from .go2_gen2_stage_two_transport import _measure, _reference
from .go2_gen2_surface import exposure
from .go2_gen2_surface_transport import registered
from .go2_robust_acceptance_registry import ID, checked_path, fingerprint, read, require
from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_surface_roles import expand


def _delivery(mechanical, ground):
    """A missed friction boundary and an unverified load are distinct failures."""
    require(all(type(value) is bool for value in (
        mechanical["bounded"], ground["reached"], ground["complete"])),
        "invalid exposure flags")
    return dict(mechanical, held_bounded=mechanical["bounded"], ground=ground,
                bounded=mechanical["bounded"] and ground["reached"] and ground["complete"])


def _receipt(job, plan, manifest):
    data = job/"work/trials"
    receipt = read(data/"receipt.json")
    names = {c["name"]+".npz" for c in plan}
    require(receipt["accepted"] is True and len(names) == len(plan)
            and names == set(receipt["files"]), "missing or duplicate role")
    for name, pin in receipt["files"].items():
        artifact = "work/trials/results/"+name
        require(manifest["artifacts"][artifact]["sha256"] == pin,
                "role manifest disagrees with receipt")
        checked_path(data, "results/"+name, pin)


def audit(root, trial, index, device, parents, *, version, pitch_feedback=None):
    """Replay all motor requests and remeasure the material and carried object.

    The caller supplies the independently recorded screen bundle. The v9
    diagnostic has no previous-policy duplicate. At v15 both v9 parents
    remain in the physical panel. Neither type authorizes an update.
    """
    require(isinstance(trial, str) and ID.fullmatch(trial), "invalid public trial")
    root = Path(root)
    folder = root/trial/"plans"
    cases = read(folder/"public.json")
    registered(cases, index)
    plan = expand(cases, parents, version=version)
    common_plant(plan)
    target = folder/"d2.json"
    require(not target.is_symlink() and read(target) == plan, "different actor schedule")
    pin = fingerprint(target)
    weights = {k: fingerprint(Path(p)) for k, p in parents.items()}
    require(weights == device["weights"], "different surface actors")
    job = root/("jobs-"+trial)/"optimized"
    manifest = verify(job)
    physical = _batch_inputs(manifest, device, pin)
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(physical == device["screen_bundle"] and fingerprint(STAND_FILE) == STAND
            and manifest["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(job/"work/trials/engine.json").values(),
            "different controller, pose or simulation plant")
    _receipt(job, plan, manifest)
    base = _reference(root, True)
    expanded = {c["name"]: c for c in plan}

    def transport(z, case, role, ref):
        # The expanded row was reconstructed from the fixed public panel,
        # including its per-role proof. Never borrow that proof from the trace.
        expected = expanded[role+"-"+case["name"]]
        ground = exposure(z, expected)
        measured = _measure(z, case, role, ref, parents, base)
        if pitch_feedback is not None:
            from .go2_gen2_surface_servo import verify_servo
            require(type(pitch_feedback) is bool and ("robust_targets" in z) == (role != "base"),
                    "missing actor trace or unknown support configuration")
            measured["servo"] = verify_servo(z, pitch_feedback=pitch_feedback)
        else:
            require("pressure_pair" not in z, "unverified additional support trace")
        return _delivery(measured, ground)

    result = compare(root, trial, weights, transport, previous=version == 15)
    require(result["plan"] == pin and set(result["records"]) == {"friction_load_arm"},
            "wrong loaded surface report")
    records = result["records"]["friction_load_arm"]
    require({role+"-"+name for role, rows in records.items() for name in rows}
            == set(expanded), "incomplete role comparison")
    result["records"]["friction_load_arm"] = dict(sorted(records.items()))
    result.update(bundle=physical, version=version, panel=index, training=False,
                  promote=False, public_only=True, analysis_only=True)
    return result
