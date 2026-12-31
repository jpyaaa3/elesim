"""Only a reviewed two-seed motion panel may cross the stage boundary."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.support import go2_gen2_surface_admission as gate
from workbench.research.support.go2_gen2_surface_schedule import scenes


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(data if isinstance(data, str) else json.dumps(data))
    return fingerprint(p)


def receipt(folder, name, files):
    return write(folder/name, "".join(f"{fingerprint(folder/p)}  {p}\n" for p in files))


@pytest.fixture(scope="module")
def floor():
    return {seed: scenes(seed, 0) for seed in gate.SEEDS}


def prepare(root, monkeypatch, floor):
    worker = root/"worker"
    check, dry = root/"v2-check232", root/"v2-audit231"
    write(check/"run.rc", "0")
    monkeypatch.setattr(gate, "PATHS", {"model": "model"})
    write(worker/"model", "model")
    physical = {"model": gate.inventory(worker/"model")}
    actors = {}
    for seed, rows in floor.items():
        write(dry/f"{seed}-floor.json", rows)
        path = root/f"jobs-upper112-edge-dr{seed}/optimized/work/trials/results/dr{seed}-v9.npz"
        path.parent.mkdir(parents=True)
        pin = save(path, np.ones(SHAPE)*seed, np.zeros(SHAPE), 9)
        signed = gate.signed(rows, seed, 0, {f"dr{seed}": path, f"nom{seed}": path})
        checks = {k: dict(first_plan=gate.digest(v)) for k, v in signed.items()}
        actors[str(seed)] = dict(pin=pin, checks=dict(floor=checks))
    plans = {}
    for uuid, device in gate.GPUS.items():
        name = "bow223" if device == 1 else "arc222"
        plans[name] = dict(uuid=uuid, device=device, actors=actors if device == 1 else {},
                           digest=gate.digest([physical, uuid, gate.IMAGE]))
    write(dry/"checked.json", dict(plans=plans))
    receipt(dry, "files.sha256", [f"{seed}-floor.json" for seed in floor])
    receipt(dry, "preflight.ok", ("files.sha256", "checked.json"))
    receipt(check, "upstream.ok", ("../v2-audit231/preflight.ok", "../v2-audit231/checked.json"))
    monkeypatch.setattr(gate, "PREFLIGHT", receipt(check, "review.ok", ("upstream.ok",)))
    return worker, {"dr"+s: data["pin"] for s, data in actors.items()}


@pytest.fixture
def delivered(tmp_path, monkeypatch, floor):
    root = tmp_path
    worker, weights = prepare(root, monkeypatch, floor)
    selector, review = root/"v2-select224", root/"v2-review225"
    write(selector/"run.rc", "0")
    write(review/"run.rc", "0")
    registration = dict(retention_sha256="retain", registration_sha256="registered")
    gpu = next(k for k, v in gate.GPUS.items() if v == 1)
    auth = dict(eligible=True, promote=False, screen="bow223arm", weights=weights, gpu_uuid=gpu,
                screen_bundle="physical", decisions={"bow223arm": "test"}, **registration)
    pin = write(selector/"approval.json", auth)
    monkeypatch.setattr(gate, "SELECTION", pin)
    write(selector/"selected", "bow223 "+pin)
    write(selector/"result.json", dict(approval=pin, streams=[0, 0], promote=False, paired_and_retained=True))
    identity = dict(stage=2, criteria_version=2, approval_sha256=pin, weights=weights,
                    bundle=auth["screen_bundle"], gpu_uuid=gpu)
    splits, panels = {}, {}
    for split, n in (("A", 96), ("B", 96), ("retention", 78)):
        summary = dict(passed=n, lost=[], unsafe=[], reject=False)
        saved = {str(s): summary for s in gate.SEEDS}
        panels[split] = dict(executed=n, missing=0, stop=False, seeds=saved)
        coverage = dict(direction={k: dict(executed=12, passed=12) for k in gate.COMMANDS},
                        stratum={k: dict(executed=32, passed=32) for k in gate.STRATA})
        splits[split] = {s: dict(**summary, passes=True, required=n, executed=n, missing=0,
                                 responded=1, **coverage) for s in saved}
    common = dict(**identity, **registration, promote=False, next_trial=None, unexecuted=[])
    for name, trials in (("development-24", [b.name for b in gate.batches(0)]), ("retention-10", gate.REPLAY)):
        files = {t: write(root/f"jobs-{t}/transport.json", {"trial": t}) for t in trials}
        header = dict(common, inputs=files)
        if name.startswith("retention"):
            header.update(panels["retention"], retained=True)
        else:
            header.update(stop=False, paired_motion=True, splits={s: panels[s] for s in ("A", "B")})
        write(selector/f"{name}.json", header)
    receipt(selector, "complete-motion.ok", ("approval.json", "result.json", "development-24.json",
                                              "retention-10.json"))
    complete = review/"completed"
    evidence = {k+".jsonl": write(complete/f"{k}.jsonl", "{}\n"*(270*n))
                for k, n in (("scores", 9), ("pairs", 8), ("scenes", 1))}
    report = dict(**identity, promote=True, final_accepted=False, next_action="stage_3",
                  subtests=auth["decisions"], splits=splits, evidence=evidence)
    path = complete/"promotion.json"
    write(path, report)
    receipt(review, "review.ok", ["completed/"+f for f in ("promotion.json", *evidence)])
    return root, worker, path


@pytest.mark.parametrize("device,screen", [(1, "bow223tip"), (2, "arc222tip")])
def test_gpu_never_selects_parent(delivered, device, screen):
    root, worker, path = delivered
    grant = gate.admit(root, worker, device)
    assert grant["source"] == "bow223" and grant["screen"] == screen
    assert grant["promotion_sha256"] == fingerprint(path)
    assert {k: fingerprint(p) for k, p in grant["parents"].items()} == grant["weights"]
    assert gate.GPUS[grant["gpu_uuid"]] == device
    assert "promotion_sha256" not in gate.preflight(root, worker, device, "bow223")


@pytest.mark.parametrize("changed", ["decision", "partial", "seed", "direction", "gpu", "lost"])
def test_receipt_cannot_authorize_failed_review(delivered, changed):
    root, worker, path = delivered
    obj = gate.read(path)
    split = obj["splits"]["B"]
    if changed == "decision":
        obj["promote"] = False
    elif changed == "partial":
        split["226102"]["executed"] = 95
    elif changed == "seed":
        del obj["splits"]["retention"]["226101"]
    elif changed == "direction":
        split["226101"]["direction"]["WQ"]["passed"] = 10
    elif changed == "gpu":
        obj["gpu_uuid"] = "different"
    else:
        split["226102"]["lost"] = ["failure"]
    write(path, obj)
    receipt(path.parents[1], "review.ok", ["completed/"+f for f in ("promotion.json", *obj["evidence"])])
    with pytest.raises(ValueError):
        gate.admit(root, worker, 2)


@pytest.mark.parametrize("name", ["worker/model", "v2-review225/run.rc", "v2-select224/result.json",
                                  "v2-check232/run.rc", "jobs-keep2-09/transport.json",
                                  "v2-review225/completed/scores.jsonl", "v2-audit231/226101-floor.json",
                                  "jobs-upper112-edge-dr226102/optimized/work/trials/results/dr226102-v9.npz"])
def test_drift_after_registration_is_rejected(delivered, name):
    root, worker, _ = delivered
    write(root/name, "3")
    with pytest.raises(ValueError):
        gate.admit(root, worker, 1)
