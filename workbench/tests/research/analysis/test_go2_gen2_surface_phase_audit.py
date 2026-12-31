"""Exercise the offline phase audit with synthetic NPZ files and no Sim worker."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_phase_audit as audit
from workbench.tests.research.analysis.test_go2_gen2_surface_divergence import scene, stage, trace


def _store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        np.savez_compressed(path, **value)
    else:
        path.write_text(json.dumps(value, sort_keys=True))
    return audit.fingerprint(path)


def _study(root, monkeypatch, *, crossing=21, mismatch=None):
    trial = "phase1"
    case = scene(crossing=crossing)
    plan = [stage(case, mask) for mask in audit.MASKS]
    path = root/trial/"plans"
    _store(path/"public.json", [case])
    pin = _store(path/"d2.json", plan)
    label = "dr226102"
    ref = dict(body=np.array([0., 0., .3]), joints=np.zeros(12), feet=np.zeros((4, 3)),
               rpy=np.zeros(3))
    stand = root/"stand.npz"
    monkeypatch.setattr(audit, "STAND_FILE", stand)
    monkeypatch.setattr(audit, "STAND", _store(stand, ref))
    original = trace(case)
    # A real late tilt and a revoked Stand in the synthetic parent.
    original["rows"][case["n"]+120, [4, 9]] = [16., 0.]
    original["plan_hash"] = "f"*64 if mismatch == "parent_plan" else "b"*64
    raw = root/("jobs-"+audit.parent(1))/"optimized/work/trials/results"/(stage(case)["name"]+".npz")
    parent_pin = _store(raw, original)
    actual = audit.rescore(raw, case, ref, label, v2=True)
    assert actual["status"] == "FAIL"
    actual.update(passed=False, sha256=parent_pin)
    if mismatch == "parent_success":
        actual["passed"] = True
    if mismatch in ("initial_hash", "command_hash", "environment_hash"):
        actual[mismatch] = "0"*64
    previous = dict(plan="b"*64, records={"friction_load_arm": {label: {case["name"]: actual}}})
    if mismatch == "parent_bytes":
        raw.write_bytes(b"replaced")

    job = root/("jobs-"+trial)
    run = job/"optimized"
    work = run/"work/trials"
    files = {}
    for entry in plan:
        z = trace(case, entry["ablate"])
        z["plan_hash"] = "c"*64 if mismatch == "child_plan" else pin
        if mismatch == "exposure":
            z["gen2_material"][crossing, 1] = .9
        if mismatch == "actor":
            z["rl_checkpoint"] = "d"*64
        name = entry["name"]+".npz"
        files[name] = _store(work/"results"/name, z)
    if mismatch == "child_bytes":
        (work/"results"/name).write_bytes(b"replaced")
    result = _store(work/"receipt.json", dict(accepted=True, files=files))
    _store(work/"engine.json", dict(native=audit.NATIVE))
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    physical = dict(sim_source={pose: dict(sha256=audit.STAND)}, research={}, model={},
                    sim_yaml={}, engine={}, dr226102={".": dict(sha256="a"*64)})
    device = dict(gpu_uuid="fakeGPU", weights={label: "a"*64},
                  screen_bundle=audit.digest([physical, "fakeGPU", "image"]))
    executor = dict(gpu_uuid="fakeGPU", roles=dict(sim=dict(image_id="image")))
    if mismatch == "bundle":
        physical["engine"] = {"different": {}}
    inputs = dict(physical, cases={".": dict(sha256=pin)})
    artifacts = {"work/trials/results/"+name: dict(sha256=sha) for name, sha in files.items()}
    manifest = _store(run/"manifest.json", dict(accepted=True, complete=True, inputs=inputs,
                                                executor=executor, artifacts=artifacts))
    state = dict(verified=dict(manifest=manifest, result=result), parent_review=audit.REVIEW,
                 training=False, promote=False)
    if mismatch == "receipt":
        state["verified"]["result"] = "0"*64
    if mismatch == "review":
        state["parent_review"] = "0"*64
    _store(job/"state.json", state)

    # Stand, servo, material, motor, independent motion and receipt checks stay real.
    # No host GPU, arm calibration, worker source tree or carrier replay is needed.
    monkeypatch.setattr(audit, "proof", lambda *args: device)
    monkeypatch.setattr(audit, "prior", lambda *args: ([case], plan, previous))
    monkeypatch.setattr(audit, "registered", lambda *args: None)
    monkeypatch.setattr(audit, "verify", lambda folder: audit.read(folder/"manifest.json"))
    monkeypatch.setattr(audit, "_reference", lambda *args: "synthetic")

    def measure(z, condition, actor, stand, paths, calibration):
        assert actor == label and condition == case and calibration == "synthetic"
        return dict(bounded=mismatch != "load")

    monkeypatch.setattr(audit, "_measure", measure)
    return audit.audit(root, 1, trial, {}, device)


@pytest.mark.parametrize("crossing,exposed", [(21, True), (64, True), (65, False)])
def test_odd_release_last_active_step_counts_but_first_brake_step_does_not(
        tmp_path, monkeypatch, crossing, exposed):
    result = _study(tmp_path, monkeypatch, crossing=crossing)
    assert result["analysis_only"] and result["public_only"]
    assert not result["training"] and not result["promote"]
    rows = result["measured"]["dr226102"]
    assert tuple(rows) == audit.MASKS
    for row in rows.values():
        assert row["score"]["status"] == "PASS" and row["score"]["final_hold"] == 300
        assert row["corrected"] is row["transport"]["ground"]["reached"] is exposed
        assert row["comparison"]["matched_prefix"] and row["motion"]["stand"]["reserve_ticks"] == 200
    assert rows["off_decel"]["comparison"]["first_write"] == 66
    assert rows["off_land"]["comparison"]["first_write"] == 90
    # The preceding even proposal is still written on each odd boundary tick.
    assert rows["off_decel"]["motion"]["peak_mrad"]["decel"] == 5.
    assert rows["off_decel"]["motion"]["servo"]["residual_torque_ticks"] == 66
    assert rows["off_land"]["motion"]["servo"]["residual_position_ticks"] == 1


def test_mechanical_failure_is_independent_of_surface_and_motion(tmp_path, monkeypatch):
    row = _study(tmp_path, monkeypatch, mismatch="load")["measured"]["dr226102"]["off_land"]
    assert row["score"]["status"] == "PASS" and row["transport"]["ground"]["reached"]
    assert not row["transport"]["held_bounded"] and not row["corrected"]


@pytest.mark.parametrize("mismatch,error", [
    ("parent_bytes", "fingerprint"), ("child_bytes", "fingerprint"),
    ("parent_plan", "changed parent"), ("child_plan", "changed parent"),
    ("bundle", "unverified phase job"), ("receipt", "unverified phase job"),
    ("review", "unverified phase job"), ("exposure", "wrong world material"),
    ("actor", "unmatched ablation"), ("parent_success", "unmatched ablation"),
    ("initial_hash", "unmatched ablation"), ("command_hash", "unmatched ablation"),
    ("environment_hash", "unmatched ablation"),
])
def test_reject_mismatched_parent_or_measurement(tmp_path, monkeypatch, mismatch, error):
    with pytest.raises(ValueError, match=error):
        _study(tmp_path, monkeypatch, mismatch=mismatch)
