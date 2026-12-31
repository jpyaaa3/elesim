"""Bind all four v15 actors to twelve independently replayed update pairs."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_receipt as gate
from workbench.research.experiments import go2_gen2_surface_roles as roles
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.research.support.go2_gen2_surface_schedule import SEEDS, UPDATES, digest, scenes, signed


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True, allow_nan=False))
    return gate.fingerprint(path)


def stamp(folder, name, paths):
    path = folder/name
    path.write_text("".join(f"{gate.fingerprint(folder/p)}  {p}\n" for p in paths))
    return name


def practice(seed, index):
    group = UPDATES[index]
    if not group.payload:
        return scenes(seed, index)
    # Only exercise the signed-plan contract here. The real Pilot geometry
    # certificate belongs to the separately frozen allocation and raw audit.
    rows = scenes(seed, 0)
    for i, c in enumerate(rows):
        del c["gen2_ideal"], c["gen2_walk_support"]
        c.update(n=495, stratum=group.stratum, dynamic=True, gen2_dynamic_support="carriage",
                 domain="gen2-arm", gen2_first=True, release_arm_servo=True, gen2_probe=dict(q=[[i, 0, 0, 0]]),
                 gen2_carry=dict(expected=dict(mode=group.payload)))
        c["scene"] = scene_id(c)
    return rows


def checkpoint(root, job, tag, version):
    path = root/f"jobs-{job}/optimized/work/trials/results/{tag}-v{version}.npz"
    path.parent.mkdir(parents=True)
    value = version+(1 if tag.startswith("dr") else -1)/4+int(tag[-1])/10
    return path, save(path, np.full(SHAPE, value), np.zeros(SHAPE), version)


@pytest.fixture(scope="module", params=[("first248", "v2-seal254"), ("buffer370", "v2-seal374"),
                                      ("joint413", "v2-seal417")])
def evidence(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("surface")
    field, seal = request.param
    first, kit = root/gate.START[field], root/"continuation"
    approvals = dict(approval_pin=digest("field"), load_pin=write(kit/"support.json", {"ok": True}))
    promoted = write(root/seal/"completed/promotion.json", {"approved": True})
    stamps = {first: [], kit: []}
    for folder in stamps:
        folder.mkdir(exist_ok=True)
        (folder/"run.rc").write_text("0\n")
    allocation, starting, final, cohorts = {}, {}, {}, {}
    for device, seed in enumerate(SEEDS, 1):
        gpu, = [key for key, index in gate.GPUS.items() if index == device]
        label = f"dr{seed}"
        parent, starting[label] = checkpoint(root, "upper112-edge-"+label, label, 9)
        parents = {f"dr{seed}": parent, f"nom{seed}": parent}
        for j, group in enumerate(UPDATES):
            folder = first if j < 2 else kit
            stem = f"{seed}-{group.name}"
            cases = practice(seed, j)
            allocation[stem+".json"] = dict(sha256=digest(cases))
            plans = signed(cases, seed, j, parents)
            jobs = {t: f"surface-{field}-{group.name}-{t}" for t in parents}
            auth = dict(device=device, gpu_uuid=gpu, screen="tip", source="bow223",
                        physical_sha256=digest(j), checked_sha256=digest(seed),
                        approval_sha256=approvals["approval_pin"], promotion_sha256=promoted)
            if j >= 2:
                auth["support_sha256"] = approvals["load_pin"]
            spec = dict(auth, jobs=jobs, parents={t: str(p) for t, p in parents.items()},
                        plans={t: digest(plan) for t, plan in plans.items()})
            records = [f"prepare-{stem}.json", stem+".json"]
            pin = write(folder/records[0], spec)
            next_paths, branches = {}, {}
            for tag, name in jobs.items():
                work, result = "../"+name, "../jobs-"+name
                v = 10+j
                path, sha = checkpoint(root, name, tag, v)
                next_paths[tag], final[tag] = path, sha
                plan = write(folder/work/"plans/d2.json", plans[tag])
                manifest = write(folder/result/"optimized/manifest.json", {"job": name})
                files = write(path.parent.parent/"receipt.json", dict(accepted=True, files={path.name: sha}))
                write(folder/result/"state.json", dict(training=True, promote=False, gpu=gpu, registration=pin,
                      promotion=promoted, verified=dict(job="optimized", manifest=manifest, result=files)))
                records.extend([work+"/plans/d2.json", result+"/state.json", result+"/optimized/manifest.json",
                                result+"/optimized/work/trials/receipt.json"])
                branches[tag] = dict(parent=gate.fingerprint(parents[tag]), plan=plan, output=sha,
                    gradient=dict(sha256=sha, steps=group.budget, effective=1, changed_pairs=1, update=v),
                    account=dict(training_only=True, promote=False, executed_ticks=group.budget,
                                 planned_ticks=group.budget, physical_scenes=group.pairs, primary_pairs=group.pairs))
            audit = dict(training_only=True, promote=False, seed=seed, update=j, branches=branches)
            write(folder/records[1], dict(audit, registration_sha256=pin, promotion_sha256=promoted))
            stamps[folder].append(stamp(folder, stem+".ok", records))
            cohorts[seed, j] = ((jobs, auth, parents, cases, plans), audit)
            parents = next_paths
    for folder, names in stamps.items():
        stamp(folder, "updates.ok", names)
    allocation_pin = write(root/"v2-audit231/allocation.json", dict(inputs=allocation, primary=104, ticks=307200))
    return root, field, kit, starting, final, approvals, cohorts, allocation_pin


@pytest.fixture
def run(evidence, monkeypatch):
    root, field, kit, starting, final, pins, data, allocation_pin = evidence
    monkeypatch.setattr(gate, "ALLOCATION", allocation_pin)
    monkeypatch.setattr(gate, "V9", dict(gate.V9, **starting))
    calls = []

    def admission(base, folder, seed, j, **kwargs):
        assert base == root and folder == (root/gate.START[field] if j < 2 else kit)
        assert kwargs == (dict(field=field, **pins) if j >= 2 else
                          dict(field=field, approval_pin=pins["approval_pin"]))
        return deepcopy(data[seed, j][0])

    def replay(base, seed, j, cases, parents, jobs, device):
        (names, auth, sources, expected, _), result = data[seed, j]
        assert base == root and (names, sources, expected) == (jobs, parents, cases)
        assert device == dict(uuid=auth["gpu_uuid"], device=auth["device"], digest=auth["physical_sha256"])
        calls.append((seed, j))
        return deepcopy(result)

    monkeypatch.setattr(gate, "inputs", admission)
    args = dict(root=root, kit=kit, field=field, **pins, continuation_inputs=admission,
                continuation_audit=replay, initial_audit=replay)
    return args, calls


def test_all_hops_and_consumer(run, evidence, tmp_path, monkeypatch):
    args, calls = run
    proof = gate.receipt(**args)
    assert calls == [(s, j) for s in SEEDS for j in range(6)]
    assert proof == dict(version=15, parents=evidence[3], weights=evidence[4])
    assert not (args["kit"]/roles.V15_RECEIPT.name).exists()
    target = tmp_path/roles.V15_RECEIPT.name
    write(target, proof)
    monkeypatch.setattr(roles, "V15_RECEIPT", target)
    monkeypatch.setattr(roles, "V9", gate.V9)
    weights, labels = roles._actors(15)
    assert weights == dict(proof["weights"], **{"prev"+t[2:]: pin for t, pin in proof["parents"].items()})
    assert len(labels) == 9


@pytest.mark.parametrize("issue", ["load_pin", "continuation_inputs", "continuation_audit", "approval_pin"])
def test_missing_permissions_or_replay_fails_before_processing(run, issue):
    args, calls = run
    args[issue] = digest("wrong") if issue == "load_pin" else None
    with pytest.raises(ValueError):
        gate.receipt(**args)
    assert not calls


@pytest.mark.parametrize("issue", ["support", "parent", "previous", "branch", "dose", "gpu", "promotion"])
def test_late_wrong_binding_cannot_emit_receipt(run, issue):
    args, calls = run
    real = args["continuation_inputs"]

    def change(root, folder, seed, update, **kw):
        jobs, auth, paths, cases, plans = real(root, folder, seed, update, **kw)
        if (seed, update) == (226102, 5):
            if issue == "support":
                auth.pop("support_sha256")
            elif issue == "parent":
                paths["nom226102"] = paths["dr226102"]
            elif issue == "previous":
                jobs["prev226102"] = jobs["dr226102"]
            elif issue == "branch":
                jobs["dr226102"] = jobs["nom226102"]
            elif issue == "dose":
                plans["nom226102"][0]["train_budget"] -= 1
            elif issue == "gpu":
                auth["device"] = 1
            else:
                auth["promotion_sha256"] = digest("other")
        return jobs, auth, paths, cases, plans

    with pytest.raises(ValueError):
        gate.receipt(**dict(args, continuation_inputs=change))
    assert not calls


@pytest.mark.parametrize("name", ["initial_audit", "continuation_audit"])
def test_independent_replay_detects_unbalanced_clocks(run, name):
    args, _ = run
    actual = args[name]

    def wrong(*a):
        report = actual(*a)
        report["branches"]["nom226101"]["account"]["executed_ticks"] -= 1
        return report

    with pytest.raises(ValueError, match="raw training replay"):
        gate.receipt(**dict(args, **{name: wrong}))


def test_changed_actor_during_long_replay(run):
    args, _ = run
    path = args["root"]/f"jobs-surface-{args['field']}-edge-dr226101/optimized/work/trials/results/dr226101-v15.npz"
    saved = path.read_bytes()

    def change(*a):
        if a[1:3] == (226102, 5):
            path.write_bytes(b"changed")
        return args["continuation_audit"](*a)

    try:
        with pytest.raises(ValueError, match="fingerprint"):
            gate.receipt(**dict(args, continuation_audit=change))
    finally:
        path.write_bytes(saved)


@pytest.mark.parametrize("path", ["continuation/run.rc", "continuation/226102-edge.json",
                                  "v2-surface255/226101-reverse.ok", "continuation/support.json",
                                  "jobs-surface-first248-grip-nom226102/optimized/work/trials/results/nom226102-v12.npz",
                                  "jobs-surface-first248-edge-dr226102/optimized/work/trials/results/dr226102-v15.npz"])
def test_changed_or_missing_receipts_and_weights(run, path):
    args, calls = run
    target = args["root"]/path.replace("first248", args["field"]).replace("v2-surface255", gate.START[args["field"]])
    saved = target.read_bytes()
    try:
        target.write_bytes(b"1\n")
        with pytest.raises(ValueError):
            gate.receipt(**args)
    finally:
        target.write_bytes(saved)
    assert not calls
