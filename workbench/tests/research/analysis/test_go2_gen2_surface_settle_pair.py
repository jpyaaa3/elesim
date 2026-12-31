"""A collection receipt is separate from a successful stop and from attribution."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_settle_pair as pair


def _trace(changed, success=True):
    n = 340
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 10:14] = 35.
    rows[82, 12] = 5.
    rows[241:, 9] = 1.
    if not success:
        rows[241, 9] = 0.
    stages = np.full(n+1, "cts", dtype="<U8")
    stages[40:80] = "place_RL"
    stages[80:100] = "settle"
    stages[100:n] = "hold"
    stages[n] = "zero"
    write = np.zeros((n, 19))
    write[:, 0] = 1.
    write[40:, 1] = 1.
    z = dict(rows=rows, stages=stages, write=write, trim_warm=np.zeros((120, 52)),
             stand=np.zeros(12), history0=np.zeros(237), arm0=np.zeros(14), mu=np.ones(4),
             arm_measured=np.zeros((n, 12)), arm_target=np.zeros((n, 4)),
             timing=np.zeros((n, 4)), fault="", solver_meta="{}")
    if changed:
        scale = np.ones(n+1)
        scale[82] = .4
        z["floor_trace"] = np.column_stack((rows[:, 0], np.cumsum(rows[:, 12] <= 5.), scale))
        write[82, 7] = .004
        rows[83, 12] = 32.
    return z


def _motion(ok):
    return dict(ticks=340, release=40, fault="", solver_free=True, independent=True,
                first_violation=None if ok else 241, status="PASS" if ok else "FAIL",
                profile="random", criteria_version=2, final_hold=100 if ok else 99)


@pytest.mark.parametrize("landed", [False, True])
def test_settle_phase_and_five_newton_boundary(landed):
    a = _trace(False, False)
    if not landed:
        a["stages"][80:-1] = "place_RL"
    summary = pair._summary(a["rows"], a["stages"], _motion(False), False)
    assert summary["failure"] == ("after_four_landings" if landed else "before_four_landings")
    assert summary["rear_loss_ticks"] == summary["loss_by_foot"]["RL"] == int(landed)
    assert summary["settle_loss_ticks"] == int(landed)
    assert summary["stop100"] is False


def test_guarded_termination_never_earns_stop100():
    a = _trace(False)
    motion = dict(_motion(False), fault="unloaded_stand", first_violation=70)
    summary = pair._summary(a["rows"], a["stages"], motion, False)
    assert not summary["stop100"] and summary["failure"] == "before_four_landings"


@pytest.mark.parametrize("cause", ["different_gpu", "different_prefix", "output_not_at_limit",
                                   "no_next_tick_response", "no_output_change"])
def test_no_claim_from_misaligned_pair(cause):
    a, b = _trace(False), _trace(True)
    if cause == "different_prefix":
        b["rows"][82, 5] += .01  # The state *at* the first write must still match.
    elif cause == "output_not_at_limit":
        b["write"][81, 7] = .01
    elif cause == "no_next_tick_response":
        b["rows"][83, 12] = 35.
    elif cause == "no_output_change":
        b["write"][82, 7] = 0.
    effect = pair._changes(a, b, cause != "different_gpu")
    assert cause in effect["exclusions"] and not effect["matched_intervention"]


def test_different_arm_target_or_counter_is_incomplete():
    a, b = _trace(False), _trace(True)
    b["arm_target"][250, 0] = .01
    with pytest.raises(ValueError, match="arm targets"):
        pair._changes(a, b, True)
    b["floor_trace"][82, 1] = 0
    with pytest.raises(ValueError, match="settling trace"):
        pair._changes(a, b, True)


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return pair.fingerprint(path)


def _seal(path, files):
    path.write_text("".join(f"{pin}  {name}\n" for name, pin in files.items()))
    return pair.fingerprint(path)


def _make(root, name, after, gpu="1"):
    review = root/("v2-"+name)
    review.mkdir()
    (review/"selected-gpu").write_text(gpu)
    ledger = {"selected-gpu": pair.fingerprint(review/"selected-gpu")}
    gpu = "GPU-"+gpu
    research = {"go2_compound_trial.py": {"sha256": pair.digest(name)}}
    if after:
        research["go2_gen2_floor_gap.py"] = {"sha256": pair.digest("gap")}
    physical = dict(research=research, model={"body": "same"})
    device = dict(gpu_uuid=gpu, screen_bundle=pair.digest([physical, gpu, "sim"]))
    for i in range(4):
        trial = name+str(i)
        mode = ("G", "H")[i%2]
        plan = [dict(name=k, key=k, seed=226101+i//2, scene=pair.digest([i, k]),
                     gen2_carry={"expected": {"mode": mode}}, split="surface_measurement",
                     gen2_stage_three=True, stratum="friction_load_arm", path="D2", n=40, tail=300,
                     analysis_only=True, promote=False) for k in pair.COMPOUND]
        pin = _json(root/trial/"plans/d2.json", plan)
        job = root/("jobs-"+trial)
        data = job/"optimized/work/trials"
        (data/"results").mkdir(parents=True)
        records, files = {}, {}
        for c in plan:
            key = c["key"]
            success = key != ("WQ" if after else "WE")
            path = data/"results"/(key+".npz")
            np.savez_compressed(path, case=json.dumps(dict(c, boot=True)), plan_hash=pin,
                                **_trace(after, success))
            files[path.name] = pair.fingerprint(path)
            records[key] = dict(scene=c["scene"], sha256=files[path.name], passed=success,
                                motion=_motion(success), delivered=True, carried=dict(bounded=True),
                                ground=dict(complete=True, reached=True))
            if after:
                old = root/f"v2-old/probe{i}.json"
                records[key]["paired_with"] = pair.read(old)["results"][key]["sha256"]
        receipt = _json(data/"receipt.json", dict(accepted=True, files=files))
        artifacts = {"work/trials/results/"+k: {"sha256": v} for k, v in files.items()}
        manifest = _json(job/"optimized/manifest.json", dict(
            complete=True, accepted=True, artifacts=artifacts,
            inputs=dict(physical, cases={".": {"sha256": pin}}),
            executor=dict(gpu_uuid=gpu, roles={"sim": {"image_id": "sim"}})))
        state = _json(job/"state.json", dict(verified=dict(manifest=manifest), gpu=gpu,
                                             experiment=name, analysis_only=True, promote=False))
        probe = _json(review/f"probe{i}.json", dict(results=records, passed=7, delivered=8, plan=pin,
                      analysis_only=True, promote=False, scope="public D2 exposure only", device=device))
        ledger[f"probe{i}.ok"] = _seal(review/f"probe{i}.ok", {
            f"probe{i}.json": probe, f"../{trial}/plans/d2.json": pin, f"../jobs-{trial}/state.json": state,
            f"../jobs-{trial}/optimized/manifest.json": manifest,
            f"../jobs-{trial}/optimized/work/trials/receipt.json": receipt})
    _seal(review/"review.ok", ledger)


@pytest.mark.parametrize("gpu", ["1", "2"])
def test_all_32_pairs_and_read_only_cli(tmp_path, capsys, gpu):
    _make(tmp_path, "old", False)
    _make(tmp_path, "new", True, gpu)
    args = [str(tmp_path), "old", "new"]
    assert pair.main(args) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["paired_scenes"] == 32 and not body["promote"] and not body["training"]
    assert body["before"]["passed"] == body["after"]["passed"] == 28
    assert body["before"]["settle_loss_ticks"] == 32
    assert len(body["brake_recovered"]) == len(body["pass_lost"]) == 4
    assert len(body["matched_brake_recovered"]) == (4 if gpu == "1" else 0)
    effect = body["records"][pair.digest([0, "WQ"])]["effect"]
    assert effect["first_write"] == effect["first_limit"] == 82
    assert effect["first_response"] == effect["first_load_response"] == 83
    target = tmp_path/"jobs-new3/optimized/work/trials/results/AE.npz"
    target.write_bytes(b"broken")
    assert pair.main(args) == 2
    assert "fingerprint" in capsys.readouterr().err
    assert target.read_bytes() == b"broken"


@pytest.mark.parametrize("study", ["../escape", "/tmp", "v2/name", ""])
def test_reject_unsafe_study_name(tmp_path, study):
    with pytest.raises(ValueError, match="invalid study names"):
        pair.compare(tmp_path, study, "other")
