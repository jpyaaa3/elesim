"""Ordered stage-three decisions from previously authenticated transport reports.

Retain the nine original role records and independent Stand masks. Only the
next authorized batch can be expanded. Development never grants promotion or
substitutes for prior-success retention and independent physical replay.
"""
from pathlib import Path

from .go2_gen2_panels import paired_motion
from .go2_gen2_stage_two_admission import ACTORS, GPU_IDS, SEEDS
from .go2_gen2_surface_field_audit import _observations, audit
from .go2_gen2_surface_field_gate import summarize
from .go2_robust_acceptance_registry import SHA256, checked_path, digest, fingerprint, read, require
from ..support.go2_gen2_surface_field_registration import (
    RECEIPT, SEEDS as FIELD_SEEDS, _panel, _worker_record, batches,
)
from ..support.go2_gen2_surface_history import check_fresh
from ..support.go2_gen2_surface_field_source import CONTROLLERS


def _identity(device, history_pin):
    weights = device["weights"]
    require(set(weights) == ACTORS and len(set(weights.values())) == len(ACTORS)
            and device["gpu_uuid"] in GPU_IDS
            and device["controller"] in CONTROLLERS
            and all(SHA256.fullmatch(k) for k in (*weights.values(), history_pin,
                    device["screen_bundle"], device["registration_sha256"], device["receipt_sha256"])),
            "missing field approval or distinct checkpoints")
    return dict(stage=3, version=15, criteria_version=2, history_sha256=history_pin,
                registration_sha256=device["registration_sha256"], controller=device["controller"],
                receipt_sha256=device["receipt_sha256"], gpu_uuid=device["gpu_uuid"],
                bundle=device["screen_bundle"], weights=weights, public_only=False,
                training=False, promote=False, final_accepted=False)


def _registry(root, identity):
    pin = identity["registration_sha256"]
    manifest = read(checked_path(root, "registration.json", pin))
    proof = read(checked_path(root, RECEIPT, identity["receipt_sha256"]))
    names = {b.name for b in batches()}
    require(proof == _worker_record(manifest, pin) and manifest["seeds"] == FIELD_SEEDS
            and set(manifest["plans"]) == set(manifest["panels"]) == names
            and len(set(manifest["panels"].values())) == len(names)
            and all(manifest[k] == identity[k] for k in
                    ("stage", "version", "criteria_version", "history_sha256",
                     "controller", "weights", "promote")), "different stage-three manifest")
    return manifest


def preflight(root, *, device, history_pin, history, excluded_pin):
    """Recheck registration once at freeze time, before opening either split.

    The caller supplies the independently authenticated exclusion ledger.
    Only the registration process needs access to both unexpanded panels.
    """
    root = Path(root)
    identity = _identity(device, history_pin)
    manifest = _registry(root, identity)
    require(manifest["excluded_sha256"] == excluded_pin and SHA256.fullmatch(excluded_pin)
            and history["controller"] == device["controller"] and history["weights"] == device["weights"]
            and history["promote"] is False, "unrelated exclusion ledger")
    panels = {s: [] for s in FIELD_SEEDS}
    for batch in batches():
        rows = read(checked_path(root, batch.name+"/plans/public.json", manifest["plans"][batch.name]))
        require(_panel(batch, rows) == manifest["panels"][batch.name], "different panel")
        panels[batch.split].extend(rows)
    require(manifest["scenes"] == check_fresh(panels, history["excluded"]),
            "changed scene allocation")
    return decision(identity, [])


def decision(identity, completed):
    """Recheck the verified sequence. Never step around an earlier stop."""
    order = list(batches())
    require(len(completed) <= len(order), "too many field trials")
    digest_map, seen, raw = {}, set(), set()
    rows = {s: [] for s in FIELD_SEEDS}
    reports, panels = {}, {}
    for split in FIELD_SEEDS:
        reports[split], panels[split] = summarize(split, [], identity["bundle"])
    for batch, (trial, pin, observations) in zip(order, completed):
        require(trial == batch.name and SHA256.fullmatch(pin) and pin not in digest_map.values()
                and len(observations) == 8, "wrong trial order, size or fingerprint")
        require(not any(s["stop"] for s in reports.values())
                and (batch.split == "A" or not reports["A"]["missing"]),
                "continued after rejection or before A")
        for item in observations:
            scene = item.case["scene"]
            require(scene not in seen, "repeated physical scene across groups")
            seen.add(scene)
            for report in item.scores.values():
                require(report["sha256"] not in raw, "reused physical record")
                raw.add(report["sha256"])
        digest_map[trial] = pin
        rows[batch.split].extend(observations)
        reports[batch.split], panels[batch.split] = summarize(
            batch.split, rows[batch.split], identity["bundle"])
    stop = any(s["stop"] for s in reports.values())
    todo = [b.name for b in order[len(completed):]]
    complete = not stop and not todo
    if complete:
        paired_motion(3, panels["A"]+panels["B"], SEEDS)
    return dict(identity, inputs=digest_map, splits=reports, stop=stop,
                eligible_for_B=not stop and not reports["A"]["missing"],
                next_trial=todo[0] if todo and not stop else None,
                unexecuted=todo, paired_motion=complete, retention_required=True,
                executed=len(seen), physical_runs=len(raw))


def _prefix(root, identity, manifest, previous):
    """Reconstruct earlier decisions using the already pinned replay files."""
    jobs = list(batches())
    inputs = previous["inputs"]
    require(set(inputs) == {b.name for b in jobs[:len(inputs)]}, "noncontiguous prior reports")
    completed, prior = [], {}
    for batch in jobs[:len(inputs)]:
        trial = batch.name
        pin = inputs[trial]
        result = read(checked_path(root, "jobs-"+trial+"/transport.json", pin))
        cases = read(checked_path(root, trial+"/plans/public.json", manifest["plans"][trial]))
        require(all(result[k] == v for k, v in identity.items())
                and result["trial"] == trial and result["split"] == batch.split
                and result["stratum"] == batch.stratum and result["panel"] == batch.index
                and result["prior_inputs"] == prior and result["analysis_only"] is True
                and set(result["records"]) == {batch.stratum}
                and set(result["stand"]) == {c["name"] for c in cases}
                and _panel(batch, cases) == manifest["panels"][trial],
                "unrelated field report or chronology")
        checked_path(root, trial+"/plans/d2.json", result["plan"])
        flags = {(n, role): tuple(mask) for n, rows in result["stand"].items()
                 for role, mask in rows.items()}
        obs = _observations(cases, result["records"][batch.stratum], flags)
        completed.append((trial, pin, obs))
        prior[trial] = pin
    require(digest(previous) == digest(decision(identity, completed)),
            "field decision does not match the reviewed prefix")
    return completed


def authorized(root, *, device, history_pin, authorization):
    """Check the entire provenance chain before a new job can claim the GPU."""
    path, pin = authorization
    previous = read(checked_path(Path(path).parent, Path(path).name, pin))
    identity = _identity(device, history_pin)
    manifest = _registry(Path(root), identity)
    completed = _prefix(Path(root), identity, manifest, previous)
    require(not previous["stop"] and previous["next_trial"] is not None,
            "no remaining admissible trial")
    return previous["next_trial"], completed


def advance(root, *, source, device, paths, history_pin, authorization):
    """Score, pin and recheck one physical acquisition. Never start the next."""
    from .go2_gen2_public_record import frozen

    root = Path(root)
    trial, completed = authorized(root, device=device, history_pin=history_pin,
                                  authorization=authorization)
    result, observations = audit(root, trial, source=source, device=device, paths=paths,
                                 history_pin=history_pin, authorization=authorization)
    report = root/("jobs-"+trial)/"transport.json"
    require(not report.is_symlink(), "indirect transport report")
    frozen(report, result)
    completed.append((trial, fingerprint(report), observations))
    return decision(_identity(device, history_pin), completed)
