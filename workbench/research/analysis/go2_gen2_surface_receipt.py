"""Read-only reconstruction of the four public v15 actors from six updates.

Run in the selected stage-three scoring snapshot. The caller supplies trusted
continuation admission and replay functions, never code from a worker path in
the evidence. No receipt is installed here. A receipt identifies checkpoints
for public comparisons only and grants no training or promotion decision.
"""
from pathlib import Path

from .go2_gen2_surface_update import audit_pair
from .go2_robust_acceptance_registry import SHA256, checked_path, fingerprint, read, require
from ..experiments.go2_gen2_actor import read as actor
from ..experiments.go2_gen2_surface_roles import V9
from ..support.go2_gen2_stage_two_dispatch import GPUS
from ..support.go2_gen2_surface_admission import _finished, _receipt
from ..support.go2_gen2_surface_launch import inputs
from ..support.go2_gen2_surface_schedule import INITIAL, SEEDS, UPDATES, digest, signed


START = {"first248": "v2-surface255", "smooth248": "v2-surface256",
         "bound320": "v2-surface343", "brace355": "v2-surface364", "buffer370": "v2-surface375",
         "joint413": "v2-surface419"}
SEAL = {"first248": "v2-seal254", "smooth248": "v2-seal254", "bound320": "v2-seal325",
        "brace355": "v2-seal362", "buffer370": "v2-seal374", "joint413": "v2-seal417"}
ALLOCATION = "3747d4d167bc4e3ca19f94ae188e68dbd1833f4ef7f8b74bb76d11767028fb12"


def _batches(folder, groups):
    _finished(folder)
    pins = _receipt(folder, "updates.ok")
    require(set(pins) == {f"{s}-{g.name}.ok" for s in SEEDS for g in groups},
            "incomplete set of paired updates")
    return pins


def _records(folder, jobs, stem, pin):
    """A paired report must be bound to both original workers."""
    files = _receipt(folder, stem+".ok", pin=pin)
    expected = {f"prepare-{stem}.json", stem+".json"}
    for name in jobs.values():
        expected.add(f"../{name}/plans/d2.json")
        expected.update(f"../jobs-{name}/{path}" for path in
                        ("state.json", "optimized/manifest.json", "optimized/work/trials/receipt.json"))
    require(set(files) == expected, "incomplete pair evidence")
    return files


def _successor(root, files, job, tag, entry, registration, index, parent):
    """Recheck the actual checkpoint, including its version, before chaining it."""
    group = UPDATES[index]
    version = INITIAL+index+1
    state = read(root/f"jobs-{job}/state.json")
    evidence = f"../jobs-{job}/optimized"
    require(state["gpu"] == registration["gpu_uuid"] and state["training"] is True
            and state["promote"] is False and state["promotion"] == registration["promotion_sha256"]
            and state["registration"] == registration["registration_sha256"]
            and state["verified"] == dict(job="optimized", manifest=files[evidence+"/manifest.json"],
                                          result=files[evidence+"/work/trials/receipt.json"]),
            "unverified training worker")
    account = entry["account"]
    gradient = entry["gradient"]
    require(entry["parent"] == fingerprint(parent)
            and entry["plan"] == files[f"../{job}/plans/d2.json"] == registration["plans"][tag]
            and account["training_only"] is True and account["promote"] is False
            and account["physical_scenes"] == account["primary_pairs"] == group.pairs
            and account["planned_ticks"] == account["executed_ticks"] == gradient["steps"] == group.budget
            and gradient["effective"] > 0 and gradient["changed_pairs"] > 0
            and gradient["update"] == version and gradient["sha256"] == entry["output"],
            "unmatched training budget, gradient or branch")
    name = f"{tag}-v{version}.npz"
    result = f"jobs-{job}/optimized/work/trials"
    recorded = read(root/result/"receipt.json")
    require(recorded["accepted"] is True and recorded["files"][name] == entry["output"],
            "unverified training output")
    path = checked_path(root, f"{result}/results/{name}", entry["output"])
    require(actor(path, entry["output"])[2] == version, "wrong checkpoint version")
    return path


def receipt(root, kit, *, field, approval_pin, load_pin, continuation_inputs, continuation_audit,
            initial_audit=audit_pair):
    """Return the exact go2_gen2_surface_roles v15 record after CPU replay.

    Use the completed second kit and the two independent approval digests.
    continuation_inputs has surface_launch.inputs' interface plus load_pin.
    Both replay callbacks have surface_update.audit_pair's interface and must
    run against the matching frozen scoring sources for their controllers.
    """
    root, kit = Path(root), Path(kit)
    require(field in START and root.is_absolute() and kit.parent == root and kit.name not in START.values()
            and not root.is_symlink() and not kit.is_symlink(), "unregistered surface study")
    require(all(isinstance(p, str) and SHA256.fullmatch(p) for p in (approval_pin, load_pin))
            and all(callable(f) for f in (continuation_inputs, initial_audit, continuation_audit)),
            "missing independent approval or replayer")
    checked_path(kit, "support.json", load_pin)
    first = root/START[field]
    pins = {**_batches(first, UPDATES[:2]), **_batches(kit, UPDATES[2:])}
    promotion = fingerprint(root/SEAL[field]/"completed/promotion.json")
    allocation = read(checked_path(root, "v2-audit231/allocation.json", ALLOCATION))
    require(allocation["ticks"] == 4*sum(g.budget for g in UPDATES) == 307200
            and allocation["primary"] == 2*sum(g.pairs for g in UPDATES) == 104,
            "different stage-three schedule")
    original = {f"dr{s}": V9[f"dr{s}"] for s in SEEDS}
    weights, outputs, reviews = {}, {}, []
    for device, seed in enumerate(SEEDS, 1):
        source = f"dr{seed}"
        initial = checked_path(root, f"jobs-upper112-edge-{source}/optimized/work/trials/"
                               f"results/{source}-v9.npz", original[source])
        parents = {name+str(seed): initial for name in ("nom", "dr")}
        for index, group in enumerate(UPDATES):
            folder = first if index < 2 else kit
            admission = inputs if index < 2 else continuation_inputs
            audit = initial_audit if index < 2 else continuation_audit
            extra = {} if index < 2 else {"load_pin": load_pin}
            jobs, auth, sources, cases, plans = admission(root, folder, seed, index, field=field,
                                                         approval_pin=approval_pin, **extra)
            require(jobs == {t: f"surface-{field}-{group.name}-{t}" for t in parents}
                    and sources == parents and auth["device"] == GPUS[auth["gpu_uuid"]] == device
                    and auth["source"] == "bow223" and auth["approval_sha256"] == approval_pin
                    and auth["promotion_sha256"] == promotion, "changed study or parent lineage")
            stem = f"{seed}-{group.name}"
            files = _records(folder, jobs, stem, pins[stem+".ok"])
            require(digest(cases) == allocation["inputs"][stem+".json"]["sha256"]
                    and digest(plans) == digest(signed(cases, seed, index, parents)),
                    "changed paired training schedule")
            spec = {k: auth[k] for k in ("device", "gpu_uuid", "screen", "source", "physical_sha256",
                                        "checked_sha256", "approval_sha256", "promotion_sha256")}
            spec.update(jobs=jobs, parents={k: str(p) for k, p in parents.items()},
                        plans={k: digest(rows) for k, rows in plans.items()})
            if index >= 2:
                require(auth.get("support_sha256") == load_pin, "missing loaded controller approval")
                spec["support_sha256"] = load_pin
            record = "prepare-"+stem+".json"
            require(read(folder/record) == spec, "different registered inputs")
            report = read(folder/(stem+".json"))
            require(report["training_only"] is True and report["promote"] is False
                    and report["seed"] == seed and report["update"] == index
                    and report["promotion_sha256"] == promotion and report["registration_sha256"] == files[record]
                    and set(report["branches"]) == set(jobs), "incomplete paired review")
            board = dict(uuid=auth["gpu_uuid"], device=device, digest=auth["physical_sha256"])
            reviews.append((audit, (root, seed, index, cases, parents, jobs, board), files[record], digest(report)))
            bound = dict(spec, registration_sha256=files[record])
            parents = {tag: _successor(root, files, jobs[tag], tag, entry, bound, index, parents[tag])
                       for tag, entry in report["branches"].items()}
        outputs.update(parents)
        weights.update({tag: row["output"] for tag, row in report["branches"].items()})

    # Check every receipt before spending time on all 307,200 ticks. Never
    # derive an actor set from receipts alone or from one seed's success.
    for audit, args, pin, expected in reviews:
        result = audit(*args)
        require(digest(dict(result, promotion_sha256=promotion, registration_sha256=pin)) == expected,
                "raw training replay differs from recorded report")
    checked_path(kit, "support.json", load_pin)
    for tag, path in outputs.items():
        checked_path(root, path.relative_to(root).as_posix(), weights[tag])
    require(set(weights) == set(V9) and INITIAL+len(UPDATES) == 15, "incomplete actor set")
    return dict(version=15, parents=original, weights=weights)
