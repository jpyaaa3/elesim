"""Rebuild the 40 disclosed field320 cases without opening the other 152.

The fixed selector and review pin identify one stopped A prefix. The next
draw uses one deterministic seed for both static loads and the first rail
batch. No training or dispatch is authorized by this registration.
"""
from copy import deepcopy
from pathlib import Path

from ..analysis.go2_gen2_stage_two_admission import _registration
from ..analysis.go2_robust_acceptance_registry import checked_path, digest, read, require
from . import go2_gen2_field_reseal as field
from . import go2_gen2_second_reseal as seal
from . import go2_gen2_stage_two_development as dev

REGISTRATION = "533a2a2add81cafaa871667d4a9f6ca099909d60939e3b8c3e4b27b183f045c8"
APPROVAL = "acdec5ce55216d615485506ec9f566257142f2699505890887ce1137ff674e3d"
DEVELOPMENT = "c81c067aec0d6c0ab5493fda4545c92027ca0dc1791d638f74fb47d7ca8746b5"
RESULT = "bba483eab65f9103b75daedad9ce40e537d330879fc75eee1631f387691f360e"
OPENED = (*field.OPENED, "dev2Aload_arm0")


def _stopped(previous):
    selector = previous/"select"
    require(not selector.is_symlink(), "indirect selector")
    auth = read(checked_path(selector, "approval.json", APPROVAL))
    old = read(checked_path(previous, "registration.json", REGISTRATION))
    result = read(checked_path(selector, "development-05.json", DEVELOPMENT))
    require(read(checked_path(selector, "result.json", RESULT)) == dict(
        approval=APPROVAL, streams=[3, 3], promote=False, paired_and_retained=False),
        "study not stopped")
    prior = old["reseal"]
    require(prior["attempt"] == 2 and prior["previous_sha256"] == field.REGISTRATION
            and tuple(prior["replaced"]) == field.OPENED
            and prior["previous_reseal"]["previous_sha256"] == field.BASE
            and all(x["new_sha256"] == old["splits"]["A"][k] and x["seed"] == 2700221
                    and x["old_sha256"] in old["history"]["regression"]
                    for k, x in prior["replaced"].items()), "lost registration lineage")
    require(auth["registration_sha256"] == result["registration_sha256"] == REGISTRATION
            and auth["screen"] == "bound320arm" and auth["eligible"] is True
            and auth["promote"] is result["promote"] is result["paired_motion"] is False
            and result["approval_sha256"] == APPROVAL and result["stop"] is True
            and result["eligible_for_B"] is False and result["next_trial"] is None
            and result["weights"] == auth["weights"] and result["bundle"] == auth["screen_bundle"]
            and result["gpu_uuid"] == auth["gpu_uuid"]
            and result["retention_sha256"] == auth["retention_sha256"] == field.RETENTION,
            "different stopped run")
    original = _registration(previous, auth)
    todo = list(original)[len(OPENED):]
    a, b = result["splits"]["A"], result["splits"]["B"]
    require(tuple(result["inputs"]) == tuple(original)[:5] == OPENED
            and result["unexecuted"] == todo and len(todo) == 19
            and a["executed"] == 40 and a["missing"] == 56 and a["stop"] is True
            and b["executed"] == 0 and b["missing"] == 96 and b["stop"] is False,
            "different exposure prefix")
    first, second = (a["seeds"][s] for s in ("226101", "226102"))
    key = "A-load_arm-WQ-0"
    require(first["passed"] == 40 and first["reject"] is False and not first["failed"]
            and not first["unsafe"] and not first["lost"]
            and second["passed"] == 39 and second["reject"] is True
            and second["action"] == "rollback" and second["lost"] == second["unsafe"] == [key]
            and second["failed"] == [dict(name=key, tick=597, reason="early_termination")],
            "different support failure")
    for name in todo:
        seal._unused(previous, selector, name)
        extra = previous/(name+"-verified.json")
        require(not extra.exists() and not extra.is_symlink(), "unrecorded exposure")
    return auth, old, original, result


def inventory(previous, *, extra):
    """Revalidate all old exposures and any additional signed public plans."""
    return _inventory(previous, _stopped(previous), extra, OPENED, 3, DEVELOPMENT)


def _inventory(previous, reviewed, extra, opened, attempt, development):
    auth, old, original, result = reviewed
    ledger = deepcopy(old["history"])
    hold = checked_path(previous/"select", "retention.json", field.RETENTION)
    require(ledger["regression"][field.RETENTION] == sorted(dev.inventory(read(hold)["cases"])),
            "retention history changed")
    field._evidence(previous, original, result, ledger, opened)
    require(set(extra) == set(ledger), "missing exclusion category")
    for category, plans in extra.items():
        for path, pin in plans.items():
            path = Path(path)
            seal._history(ledger, checked_path(path.parent, path.name, pin), category)
    seen = sorted({scene for sources in ledger.values() for ids in sources.values() for scene in ids})
    reserved = {c["scene"] for name, rows in original.items() if name not in opened for c in rows}
    require(len(reserved) == 192-8*len(opened) and reserved.isdisjoint(seen),
            "overlap with unopened panel")
    proof = dict(previous_sha256=auth["registration_sha256"], approval_sha256=result["approval_sha256"],
                 development_sha256=development, retention_sha256=field.RETENTION,
                 previous_reseal=old["reseal"], inventory_sha256=digest(ledger),
                 attempt=attempt, replaced={})
    return auth, original, dict(old, history=ledger, exposed=seen, reseal=proof)


def register(out, *, previous, extra, verify_pin=None):
    """Generate once or independently reconstruct the signed files in place."""
    return _register(out, previous, extra, verify_pin, inventory, OPENED, 2700321)


def _register(out, previous, extra, verify_pin, review, opened, seed):
    require(not out.resolve().is_relative_to(previous.resolve()) and not out.is_symlink(),
            "output inside stopped study or indirect")
    if verify_pin is None and out.exists():
        raise FileExistsError(out)
    auth, original, meta = review(previous, extra=extra)
    files = field._derive(previous, original, meta, opened=opened, seed=seed)
    if verify_pin is None:
        verify_pin = field._publish(out, files, meta)
    else:
        checked_path(out, "registration.json", verify_pin)
        require(dev._hash(field._encode(meta)) == verify_pin, "different registration")
        for rel, raw in files.items():
            checked_path(out, rel, dev._hash(raw))
    _registration(out, dict(auth, registration_sha256=verify_pin))
    return verify_pin
