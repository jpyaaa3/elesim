"""Replay the two development updates under externally registered E2/E1 plans.

The caller supplies the ordered plan independently of the worker folder. No
evaluation sample, enrollment generator or Python file in the run is imported.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import go2_robust_training_sensors as sensors
from .go2_robust_acceptance_contribution import Training
from .go2_robust_acceptance_registry import (
    COMPOUND, checked_path, digest, fingerprint, read, require,
)
from .go2_robust_training_audit import replay
from ..experiments import go2_robust_context as context
from ..experiments import go2_robust_reserve_cases as physics


_INITIAL = "/trial/plans/initial.npz"
_SOURCES = (
    "compound_boot", "compound_domains", "robust_domain", "compound_trial", "compound_finish",
    "repair_finish", "repair_reward", "repair_routes", "repair_response", "reverse_pivot",
    "robust_context", "robust_train", "robust_actor", "robust_control",
    "robust_reward", "robust_binary", "robust_routes", "lead_admission", "arm_settle",
)


def _registration(entries, expected_plan, initial, *, brake_first=False):
    require(isinstance(expected_plan, list) and expected_plan
            and digest(entries) == digest(expected_plan), "unregistered training plan")
    role = entries[0]["branch"]
    kind, seed = role.split("-")
    require(kind in ("nominal", "dr") and seed.isdecimal() and str(int(seed)) == seed,
            "unknown training branch")
    randomized = kind == "dr"
    blocks = [[c for c in entries if c["train_block"] == j] for j in range(2)]
    require(all(blocks) and blocks[0] + blocks[1] == entries, "expected two ordered blocks")
    seen = set()
    for j, cases in enumerate(blocks):
        budget = sum(c["n"]+220 for c in cases if not c["train_reserve"])
        require(budget > 0 and len(cases) % 2 == 0, "missing paired trajectories")
        channels = (0, 1, 2) if j == int(brake_first) else (3, 4, 5, 6)
        for i, (a, b) in enumerate(zip(cases[::2], cases[1::2], strict=True)):
            spec = a["robust"]
            context._validate(spec)
            require(a["branch"] == role and a["split"] == "train" and a["path"] == "D2"
                    and a["key"] in COMPOUND and a["tail"] == 220 and a["train_slot"] == i
                    and a["train_budget"] == budget and spec["explore"] in channels
                    and spec["path"] == _INITIAL and spec["sha256"] == initial
                    and spec["noise"] not in seen and spec["sign"] == 1
                    and a["name"] == f"{role}-b{j}-p{i}-s1"
                    and b == dict(a, name=a["name"][:-1]+"0", robust=dict(spec, sign=-1)),
                    "unmatched decision pair")
            seen.add(spec["noise"])
            f = a["family"]
            require(f in (1, 2, 6, 7) and a["suite"] == ("E2" if randomized else "E1")
                    and a["group"] == (str(f) if randomized else "H")
                    and all(a[k] == v for k, v in physics._hashes(a).items())
                    and a["cmd"] == physics.velocity(a["key"]) and a["switch"] == [],
                    "wrong family, command or physical registration")
            sensors._schedule(a)
            if randomized:
                physics._validate_physics(a)
                require(not a["dynamic"] or a.get("arm_diagnostics") and a.get("release_arm_servo"),
                        "missing physical arm diagnostics")
            else:
                require(a["pose"] == "home" and not a["dynamic"] and not a["events"]
                        and a["physical"]["terrain"] == {"kind": "flat"}, "nominal arm or terrain")
    return role, int(seed), randomized, blocks


def _inputs(folder, plan, files, *, repeat=False):
    manifest = folder/"checks/inputs.sha256"
    files[str(manifest.relative_to(folder.parent))] = fingerprint(manifest)
    listed = {}
    for line in manifest.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name not in listed, "repeated input")
        path = checked_path(folder, name, sha)
        files[str(path.relative_to(folder.parent))] = sha
        listed[name] = sha
    active = Path(__file__).resolve().parents[1]/"experiments"
    src = {p.name: listed.get("src/"+p.name) for p in (folder/"src").glob("*.py")}
    ref = "src/home_gait/loaded_stand.npz"
    require(all(src.values()) and {str(plan.relative_to(folder)), "plans/initial.npz", ref}
            <= listed.keys(), "missing registered input")
    for module in _SOURCES:
        filename = "go2_"+module+".py"
        expected = fingerprint(active/filename)
        if repeat and module == "robust_context":
            from ..experiments.go2_robust_repeat_plan import worker_sha
            expected = worker_sha(active/filename)
        require(src.get(filename) == expected,
                "training source differs from auditor "+filename)
    with np.load(folder/ref, allow_pickle=False) as z:
        reference = z["feet"]
        require(reference.shape == (4, 3) and np.isfinite(reference).all(), "invalid Stand")
    return reference, digest(src)


def _compare(actual, expected, field):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, "shape mismatch "+field)
    if b.dtype.kind in "USiub":
        require(a.dtype.kind == b.dtype.kind and np.array_equal(a, b), "changed "+field)
    else:
        require(a.dtype.kind == b.dtype.kind and np.isfinite(a).all() and np.isfinite(b).all()
                and np.allclose(a, b, atol=1.e-9, rtol=1.e-9), "changed "+field)


def _trial(folder, source, item, remaining, j, row, checkpoint, reference, w, v, files):
    name = source["name"]
    require(item["name"] == name and remaining > 0, "unregistered trajectory")
    file = checked_path(folder, "results/"+name+".npz", item["sha256"])
    files[str(file.relative_to(folder.parent))] = item["sha256"]
    spec = dict(source["robust"], sha256=row["from_sha256"],
                path="/out/"+checkpoint.name if j else _INITIAL)
    case = dict(source, boot=True, training_limit=min(remaining, source["n"]+220), robust=spec)
    with np.load(file, allow_pickle=False) as z:
        raw = dict(z)
    require(str(raw["plan_hash"]) == row["plan_hash"] and raw["rl_updates"].item() == j,
            "wrong plan or actor revision")
    observation = sensors.delivered(raw, case)
    err = replay(raw, case, checkpoint, reference)
    data = context.credit(raw, w, v)
    credit = file.with_suffix(".credit.npz")
    files[str(credit.relative_to(folder.parent))] = fingerprint(credit)
    with np.load(credit, allow_pickle=False) as saved:
        require(set(data) == set(saved.files), "missing credit fields")
        for field, expected in data.items():
            _compare(saved[field], expected, field)
    length = len(data["reward"])
    require(length == item["steps"] == observation["motor_ticks"] == observation["actor_samples"]
            and len(raw["rl_options"]) == item["options"] and str(raw["fault"]) == item["fault"]
            and item["budget_cut"] is observation["truncated"]
            and np.isclose(item["reward"], data["reward"].sum(), atol=1.e-9, rtol=1.e-9),
            "wrong trial duration, termination or return")
    measure = dict(case=name, registration_sha256=digest(source),
                   steps=length, choices=len(raw["rl_options"]), replay_error=err,
                   fault=str(raw["fault"]), peak=data.get("residual_peak", 0.),
                   limited=data.get("limited", 0.), block=j, family=case["family"],
                   suite=case["suite"], delay=case["delay"], command=case["key"],
                   channel=spec["explore"], occurrence=spec["occurrence"],
                   reserve=case["train_reserve"], target=context.target_name(spec),
                   window=spec.get("window"), budget_cut=observation["truncated"],
                   physical=observation["physical"], issues=observation["issues"])
    if not data["empty"]:
        option = data["options"][int(data["experiment"][0])]
        measure.update(head=context.head(int(option[1]), option[7:]),
                       chosen=int(option[0]), phase=str(data["phase"]))
    return case, data, measure


def one(folder, expected_plan, *, brake_first=False):
    """Return role, Training, per-trial observations and relative file hashes."""
    folder = Path(folder)
    plan = folder/"plans"/(folder.name+".json")
    entries = read(plan)
    checkpoint = folder/"plans/initial.npz"
    initial = fingerprint(checkpoint)
    role, seed, randomized, blocks = _registration(entries, expected_plan, initial,
                                                  brake_first=brake_first)
    files = {}
    reference, architecture = _inputs(folder, plan, files)
    w, v, step = context.load(checkpoint, initial)
    require(not step and not w.any() and not v.any(), "expected zero context initialization")
    log = folder/"results"/(role+".json")
    files[str(log.relative_to(folder.parent))] = fingerprint(log)
    timeline = read(log)
    require(len(timeline) == 2, "missing update")
    measures, discarded = [], []
    for j, (row, cases) in enumerate(zip(timeline, blocks, strict=True)):
        remaining = cases[0]["train_budget"]
        require(row["batch"] == j and row["steps"] == remaining
                and row["plan_hash"] == fingerprint(plan)
                and row["from_sha256"] == fingerprint(checkpoint), "update chronology")
        require(0 < len(row["trajectories"]) <= len(cases), "missing or excess trajectories")
        batch = []
        for i, item in enumerate(row["trajectories"]):
            case, data, measure = _trial(folder, cases[i], item, remaining, j, row, checkpoint,
                                         reference, w, v, files)
            remaining -= measure["steps"]
            measures.append(measure)
            batch.append((case, data))
        require(remaining == 0, "unspent training budget")
        effects = []
        _, reasons = context.matched(batch, effects=effects)
        first_write = {effect["pair"]: effect["motor"] for effect in effects}
        for record, reason, (case, _) in zip(measures[-len(batch):], reasons, batch, strict=True):
            record.update(used=not reason, discard_reason=reason,
                          motor=first_write.get(case["robust"]["noise"]))
            if reason:
                discarded.append(reason)
        a, b, stats = context.improve(batch, w, v)
        _compare(row["statistics"], stats, "update statistics")
        require(digest(row["coverage"]) == digest(context.coverage(cases, batch, stats)),
                "wrong decision coverage")
        checkpoint = checked_path(folder, f"results/{role}-v{j+1}.npz", row["to_sha256"])
        files[str(checkpoint.relative_to(folder.parent))] = row["to_sha256"]
        w, v, step = context.load(checkpoint, row["to_sha256"])
        require(step == j+1, "skipped update")
        _compare(w, a, "actor")
        _compare(v, b, "critic")
    require(w.any() and v.any(), "policy never changed")
    report = Training(seed, randomized, False, sum(m["steps"] for m in measures), 2, step,
                      len(measures)-len(discarded), len(discarded), tuple(sorted(set(discarded))),
                      initial, architecture, fingerprint(checkpoint))
    return role, report, measures, files
