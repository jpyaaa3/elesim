"""The public loaded comparison cannot become an implicit training approval."""
from copy import deepcopy
import json

import pytest

from workbench.research.support import go2_gen2_surface_continue as chain
from workbench.research.support import go2_gen2_surface_evidence as evidence
from workbench.research.support.go2_gen2_surface_launch import tasks as early_tasks


@pytest.mark.parametrize("study", [evidence.BUFFER_STUDY, evidence.JOINT_STUDY])
@pytest.mark.parametrize("change", ["none", "yaw", "brake", "actor", "gpu", "plant"])
def test_buffer_only_changes_verified_brake(tmp_path, monkeypatch, change, study):
    brake = "go2_repair_finish.py"
    old = {"research": {brake: {}, evidence.TRIAL: {}}, "plant": {"a": 1}}
    expected = deepcopy(old)
    path = tmp_path/"data"
    path.write_bytes(b"1")
    expected["research"][brake] = dict(bytes=1, sha256=evidence.FIELD_BRAKES[study.field].sha256)
    device = dict(weights=dict(evidence.V9), screen="bow223tip",
                  gpu_uuid=next(k for k, v in evidence.GPUS.items() if v == 1))
    if change == "yaw":
        expected["research"]["go2_gen2_steer_window.py"] = {}
    if change == "brake":
        expected["research"][brake] = {}
    if change == "actor":
        device["weights"].pop("dr226101")
    if change == "gpu":
        device["gpu_uuid"] = next(k for k, v in evidence.GPUS.items() if v == 2)
    if change == "plant":
        expected["plant"]["a"] = 2
    monkeypatch.setattr(evidence, "_receipt", lambda *a, **kw: {study.carry+"a2.json": "pin"})
    monkeypatch.setattr(evidence, "checked_path", lambda *a: path)
    monkeypatch.setattr(evidence, "read", lambda p: device)
    monkeypatch.setattr(evidence, "specimen", lambda *a: (old, None))
    monkeypatch.setattr(evidence, "_check_bundle", lambda *a: None)
    monkeypatch.setattr(evidence, "worker_inputs", lambda p: expected)
    if change == "none":
        assert evidence._buffer_specimen(tmp_path, 2, study) == (expected, device)
    else:
        with pytest.raises(ValueError, match="different buffer"):
            evidence._buffer_specimen(tmp_path, 2, study)


def test_buffer_preflight_cannot_replace_delivery(tmp_path):
    folder = tmp_path/"v2-carry376"
    folder.mkdir()
    (folder/"preflight.ok").write_text("prepared")
    with pytest.raises(ValueError, match="incomplete study"):
        evidence.buffer_delivery(tmp_path)
    with pytest.raises(ValueError, match="incomplete study"):
        evidence.support(tmp_path, "buffer370")


def test_buffer_requires_the_designated_replay_and_same_measurements(tmp_path, monkeypatch):
    folder = tmp_path/"v2-delivery382"
    folder.mkdir()
    (folder/"run.rc").write_text("0")
    (folder/"delivery.json").write_text('{"passed":7}')
    pins = {"preflight.ok": "different", "delivery.json": "pin", "../v2-carry376/review.ok": "pin"}
    monkeypatch.setattr(evidence, "_receipt", lambda *a, **kw: pins)
    monkeypatch.setattr(evidence, "_buffer_records", lambda *a: {"passed": 7})
    with pytest.raises(ValueError, match="unverified loaded replay"):
        evidence.support(tmp_path, "buffer370")
    pins["preflight.ok"] = evidence.DELIVERY
    assert evidence.support(tmp_path, "buffer370") == {"passed": 7}
    (folder/"delivery.json").write_text('{"passed":8}')
    with pytest.raises(ValueError, match="loaded replay changed"):
        evidence.support(tmp_path, "buffer370")


def panel():
    names = {f"surface3-carry-3-{k}" for k in evidence.KEYS}
    case = dict(initial_hash="I", environment_hash="E", command_hash="C", ticks=780,
                criteria_version=2, profile="random", solver_free=True, independent=True,
                fault="", reached=True, passed=True, status="PASS", transport=dict(
                    mode="H", load_kg=1., held_bounded=True, bounded=True,
                    ground=dict(ticks=780, complete=True, reached=True),
                    arm=dict(readback_confirmed=True), rates=dict(complete=True),
                    geometry=dict(bounded=True), servo=dict(
                        torque_ticks=504, position_ticks=276, max_error_Nm=1.e-6,
                        residual_torque_ticks=0, residual_position_ticks=0)))
    labels = {"base", *evidence.V9, "off226101", "off226102"}
    return names, {label: {k: deepcopy(case) for k in names} for label in labels}


def test_public_diagnostics_preserve_failures_and_separate_delivery():
    names, data = panel()
    row = data["dr226101"]["surface3-carry-3-WE"]
    row.update(fault="body_envelope", passed=False, reached=False, status="FAIL")
    row["transport"]["bounded"] = False
    row["transport"]["ground"]["complete"] = False
    result = evidence._roles(data, names, "H", 1.)
    assert result["dr226101"] == dict(passed=7, exposed=7, faults=1)
    assert result["base"] == result["off226102"] == dict(passed=8, exposed=8, faults=0)


@pytest.mark.parametrize("what", ["omitted", "force", "joint", "noisy", "off", "mass",
                                  "arm", "floor", "history", "stand", "exposure", "scene"])
def test_actor_or_plant_mutation_fails(what):
    names, data = panel()
    key = "surface3-carry-3-AE"
    row = data["off226101"][key]
    m = row["transport"]
    if what == "omitted":
        del data["base"][key]
    elif what == "force":
        m["servo"]["residual_torque_ticks"] = 1
    elif what == "joint":
        m["servo"]["residual_position_ticks"] = 1
    elif what == "noisy":
        m["servo"]["max_error_Nm"] = .1
    elif what == "off":
        row.update(status="FAIL", passed=False)
    elif what == "mass":
        m["load_kg"] = .75
    elif what == "arm":
        m["arm"]["readback_confirmed"] = False
    elif what == "floor":
        m["ground"]["reached"] = False
    elif what == "history":
        m["servo"]["position_ticks"] = 271
    elif what == "stand":
        row["passed"] = False
    elif what == "exposure":
        for r in data["dr226101"].values():
            r.update(passed=False, reached=False)
            r["transport"].update(held_bounded=False, bounded=False)
    else:
        row["command_hash"] = "changed"
    with pytest.raises(ValueError):
        evidence._roles(data, names, "H", 1.)


@pytest.mark.parametrize("part", ["research", "engine", "sim_source", "model"])
def test_only_signed_branch_guard_may_differ(part):
    base = {k: {"support.py": {"sha256": "old"}} for k in evidence.PATHS}
    base["research"][evidence.TRIAL] = {"sha256": "preflight"}
    worker = deepcopy(base)
    worker["research"][evidence.TRIAL] = {"sha256": evidence.TRAINING[True]}
    evidence.check_worker(base, worker, True)
    with pytest.raises(ValueError):
        evidence.check_worker(base, worker, False)
    worker[part]["support.py"]["sha256"] = "next"
    with pytest.raises(ValueError):
        evidence.check_worker(base, worker, True)


def test_all_paths_are_paired_and_disjoint():
    jobs = set()
    for field in chain.EARLY:
        for seed in chain.SEEDS:
            ticks = 0
            for i, group in enumerate(chain.UPDATES):
                pair = chain.tasks(seed, i, field=field)
                if i < 2:
                    assert pair == early_tasks(seed, i, field=field)
                else:
                    ticks += group.budget
                assert set(pair) == {"dr"+str(seed), "nom"+str(seed)}
                jobs.update(pair.values())
            assert ticks == 56160
    assert set(chain.EARLY) == {"first248", "smooth248", "bound320", "brace355", "buffer370", "joint413"}
    assert len(jobs) == 144


@pytest.mark.parametrize("bad", [-1, 0, 1, 6, True, 2.])
def test_no_restart_at_earlier_or_unknown_update(tmp_path, bad):
    with pytest.raises(ValueError):
        chain.inputs(tmp_path, tmp_path/"new", 226101, bad, field="first248",
                     approval_pin="a"*64, load_pin="b"*64)


def test_no_unverified_promotion_or_delivery(tmp_path):
    with pytest.raises((OSError, ValueError)):
        chain.inputs(tmp_path, tmp_path/"new", 226101, 2, field="smooth248",
                     approval_pin="a"*64, load_pin="b"*64)
    with pytest.raises((OSError, ValueError)):
        evidence.support(tmp_path, "first248")


def test_strict_branch_chain(tmp_path, monkeypatch):
    seed = 226102
    field = "first248"
    group = chain.UPDATES[2]
    kit = tmp_path/"next"
    kit.mkdir()
    jobs = chain.tasks(seed, 2, field=field)
    plans = {k: [k] for k in jobs}
    parents = {k: tmp_path/f"{k}-v11.npz" for k in jobs}
    monkeypatch.setattr(chain, "practice", lambda *args: [])
    monkeypatch.setattr(chain, "signed", lambda *args: plans)
    auth = dict(gpu_uuid="device", device=2, source="bow223", screen="arc222tip",
                physical_sha256="loaded", approval_sha256="review", checked_sha256="dry",
                promotion_sha256="approval")
    start = dict(auth, jobs=jobs, parents={k:str(v) for k,v in parents.items()},
                 plans={k:chain.digest(p) for k,p in plans.items()}, support_sha256="support")
    report = dict(seed=seed, update=2, promote=False, training_only=True,
                  promotion_sha256="approval", branches={})
    paths = []

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        paths.append(path)
        return chain.fingerprint(path)

    pin = write(kit/"prepare-226102-grip.json", start)
    report["registration_sha256"] = pin
    for tag, name in jobs.items():
        parents[tag].write_text("input "+tag)
        plan = write(tmp_path/name/"plans/d2.json", plans[tag])
        job = tmp_path/("jobs-"+name)
        dest = job/"optimized/work/trials"
        filename = tag+"-v12.npz"
        out = write(dest/"results"/filename, tag)
        files = write(dest/"receipt.json", dict(accepted=True, files={filename:out}))
        manifest = write(job/"optimized/manifest.json", dict(ok=True))
        write(job/"state.json", dict(training=True, promote=False, registration=pin,
              promotion="approval", gpu="device", verified=dict(manifest=manifest, result=files)))
        report["branches"][tag] = dict(parent=chain.fingerprint(parents[tag]), plan=plan,
            output=out, account=dict(executed_ticks=group.budget),
            gradient=dict(effective=2, steps=group.budget, sha256=out))
    write(kit/"226102-grip.json", report)
    ledger = kit/"226102-grip.ok"
    ledger.write_text("".join(f"{chain.fingerprint(p)}  " +
                      (p.name if p.parent == kit else "../"+p.relative_to(tmp_path).as_posix())+"\n"
                      for p in paths))
    args = (tmp_path, kit, auth, parents, seed, 2, field)
    children = chain._successor(*args, "support")
    assert {tag: p.name for tag, p in children.items()} == {tag:tag+"-v12.npz" for tag in jobs}
    with pytest.raises(ValueError):
        chain._successor(*args, "wrong")
    parents["dr226102"].write_text("other seed")
    with pytest.raises(ValueError):
        chain._successor(*args, "support")


def test_joint_refuses_earlier_brake_delivery(tmp_path, monkeypatch):
    folder = tmp_path/evidence.JOINT_STUDY.delivery
    folder.mkdir()
    (folder/"run.rc").write_text("0")
    pins = {"preflight.ok": evidence.DELIVERY, "delivery.json": "pin", "../v2-carry418/review.ok": "pin"}
    monkeypatch.setattr(evidence, "_receipt", lambda *a, **kw: pins)
    with pytest.raises(ValueError, match="unverified loaded replay"):
        evidence.support(tmp_path, "joint413")
