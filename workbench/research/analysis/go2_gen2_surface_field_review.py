"""Read-only, independent replay of the stage-three development evidence.

Run review(root, source=source, device=device, paths=paths, history_pin=pin,
approvals=states) with the original preflight and advance dictionaries, in
order. Their frozen files are root/approvals/00.json through the last decision.
The caller supplies the authenticated field device and six checkpoint paths.
The scoring environment needs the frozen field and actor receipts, calibration
tree, Stand and all raw records of the completed jobs. No trial is launched.
"""
from hashlib import sha256
import json
from pathlib import Path

from .go2_gen2_surface_field_admission import _identity, _registry, decision
from .go2_gen2_surface_field_audit import audit
from .go2_gen2_surface_field_gate import SIZE, WIDTH
from .go2_robust_acceptance_registry import SHA256, checked_path, digest, read, require
from ..support.go2_gen2_stage_two_development import _check_b
from ..support.go2_gen2_surface_field_source import STUDIES
from ..support.go2_gen2_surface_field_registration import RECEIPT, _verified_history, batches


def _registration(root, source, identity):
    """Check all registered IDs without opening any unexecuted physical inputs."""
    manifest = _registry(root, identity)
    require(identity["controller"] in STUDIES, "unregistered field controller")
    study = STUDIES[identity["controller"]]
    history, pin = _verified_history(source, identity["history_sha256"], brake=study.brake)
    require(manifest["excluded_sha256"] == pin and SHA256.fullmatch(pin)
            and history["controller"] == identity["controller"]
            and history["weights"] == identity["weights"] and history["promote"] is False,
            "unrelated field history")
    scenes = manifest["scenes"]
    require(set(scenes) == {"A", "B"} and all(isinstance(ids, list) and len(ids) == SIZE
            and all(isinstance(x, str) and SHA256.fullmatch(x) for x in ids)
            for ids in scenes.values()), "incomplete field registration")
    ids = set(scenes["A"] + scenes["B"])
    require(len(ids) == 2*SIZE and history["excluded"] and ids.isdisjoint(history["excluded"]),
            "reused field scene")
    return manifest


def _approval(root, number, supplied):
    # Reproduce frozen()'s exact single-record encoding without ever calling
    # its writer. The following batch binds these bytes, not a sorted digest.
    require(isinstance(supplied, dict), "expected a frozen decision")
    raw = json.dumps(supplied, indent=2, allow_nan=False) + "\n"
    pin = sha256(raw.encode()).hexdigest()
    name = f"approvals/{number:02}.json"
    return checked_path(root, name, pin), pin


def _outcome(status, count):
    passed = status["paired_motion"]
    boundary = not status["stop"] and count*WIDTH == SIZE
    if boundary:
        _check_b(status)
    require(status["stop"] or boundary or passed, "cannot review an arbitrary unfinished prefix")
    require(status["executed"] == count*WIDTH and status["physical_runs"] == 9*count*WIDTH
            and status["retention_required"] is True
            and status["promote"] is status["final_accepted"] is False,
            "incomplete replay or unauthorized promotion")
    return dict(can_enter_B=boundary, motion_passed=passed,
                next_action="stop" if status["stop"] else "evaluate_B" if boundary else "retention")


def review(root, *, source, device, paths, history_pin, approvals):
    """Re-audit a rejected prefix, the A/B boundary or both complete splits.

    A review is not an authorization file. B still consumes the last frozen
    decision. Motion success still needs independent retention and promotion.
    """
    root, source = Path(root), Path(source)
    order = list(batches())
    require(isinstance(approvals, list) and 1 < len(approvals) <= len(order)+1,
            "missing or excessive field decisions")
    identity = _identity(device, history_pin)
    manifest = _registration(root, source, identity)
    status = decision(identity, [])
    require(digest(approvals[0]) == digest(status), "different initial field decision")
    previous = _approval(root, 0, approvals[0])
    pins = {"registration.json": identity["registration_sha256"], RECEIPT: identity["receipt_sha256"],
            "approvals/00.json": previous[1]}
    completed = []
    for index, supplied in enumerate(approvals[1:]):
        batch = order[index]
        trial = batch.name
        # Only the independently rebuilt prefix can select the next trial.
        # Never use the submitted result as permission to read another scene.
        require(not status["stop"] and status["next_trial"] == trial, "continued after field stop")
        if batch.split == "B":
            _check_b(status)
        current = _approval(root, index+1, supplied)
        pins[current[0].relative_to(root).as_posix()] = current[1]
        inputs = supplied.get("inputs")
        require(isinstance(inputs, dict) and trial in inputs
                and inputs == {**status["inputs"], trial: inputs[trial]},
                "different field report sequence")
        report = f"jobs-{trial}/transport.json"
        pin = pins[report] = inputs[trial]
        saved = read(checked_path(root, report, pin))
        require(saved["decision_sha256"] == previous[1] and saved["trial"] == trial
                and saved["prior_inputs"] == status["inputs"], "unbound field report")
        for name, sha in (("public", manifest["plans"][trial]), ("d2", saved["plan"])):
            path = f"{trial}/plans/{name}.json"
            checked_path(root, path, sha)
            pins[path] = sha
        measured, observations = audit(root, trial, source=source, device=device, paths=paths,
                                       history_pin=history_pin, authorization=previous)
        require(digest(measured) == digest(saved), "independent field replay disagrees")
        start = index*WIDTH % SIZE
        require([o.case["scene"] for o in observations] ==
                manifest["scenes"][batch.split][start:start+WIDTH], "different field scene order")
        completed.append((trial, pin, observations))
        status = decision(identity, completed)
        require(digest(supplied) == digest(status), "different cumulative field decision")
        previous = current

    result = _outcome(status, len(completed))
    for name, pin in pins.items():
        checked_path(root, name, pin)
    approval_pins = {k: v for k, v in pins.items() if k.startswith("approvals/")}
    require({p.name for p in (root/"approvals").iterdir() if p.suffix == ".json"}
            == {Path(k).name for k in approval_pins}, "omitted or stale field approval")
    return dict(identity, **result, approval_pins=approval_pins, inputs=status["inputs"],
                splits=status["splits"], stop=status["stop"], unexecuted=status["unexecuted"],
                executed=status["executed"], physical_runs=status["physical_runs"],
                paired_motion=status["paired_motion"], retention_required=True, analysis_only=True)
