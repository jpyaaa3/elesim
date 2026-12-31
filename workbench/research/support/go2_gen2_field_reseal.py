"""Replace the 32 opened static loads of the stopped field248 study.

The original draw still owns the remaining 64 A and all 96 B inputs. Keep its
seed and the complete intermediate replacement proof. Supply newly exposed
training, screening and regression plans explicitly. No dispatch or approval.
"""
from copy import deepcopy
import json
from pathlib import Path

from ..analysis.go2_gen2_stage_two_admission import GPU, LABELS, _registration
from ..analysis.go2_robust_acceptance_registry import SHA256, checked_path, read, require
from . import go2_gen2_second_reseal as seal
from . import go2_gen2_stage_two_development as dev
from .go2_gen2_criteria import RANDOM, criteria

BASE = "dced88f4a435c849c7430f0ca88e6ea21edfa38ae631d28a905691770ff8bb2c"
REGISTRATION = "02080f0a61d8f4b46c3ff1e2f7a84df1deb937884a7c44ba36001cb7e6b941d6"
APPROVAL = "c8a0666cdcdfb44ab81e1290b63057e1110a7e298ce4159603f17b066477ffbb"
DEVELOPMENT = "95a252ca188ccd054d60c0bd67ccfa256491bbffd6919547bb2f13dff8362f22"
RETENTION = "fcbf9586b0b590f950a54979d1778afe11a438dc016e66e08cf09b35d41bb2e6"
OPENED = tuple("dev2Aload"+str(i) for i in range(4))
FAILURE = {"226101": (675, "home100"), "226102": (552, "tilt")}


def _lineage(old, attempt):
    prior = old["reseal"]
    require(old["attempt"] == 0 and old["seeds"] == {"A": 2700021, "B": 2700022}
            and prior["previous_sha256"] == BASE and prior["attempt"] == 1
            and list(prior["replaced"]) == list(OPENED[:2])
            and type(attempt) is int and attempt == 2, "wrong field replacement generation")
    for name, item in prior["replaced"].items():
        require(item["seed"] == 2700121 and item["new_sha256"] == old["splits"]["A"][name]
                and item["old_sha256"] in old["history"]["regression"],
                "missing earlier replacement provenance")


def _stopped(auth, result, todo):
    a, b = (result["splits"][s] for s in "AB")
    require(auth["screen"] == "first248arm" and auth["eligible"] is True
            and auth["promote"] is False and result["stage"] == result["criteria_version"] == 2
            and result["approval_sha256"] == APPROVAL
            and result["registration_sha256"] == auth["registration_sha256"] == REGISTRATION
            and result["retention_sha256"] == auth["retention_sha256"] == RETENTION
            and result["retention_required"] is True and result["gpu_uuid"] == auth["gpu_uuid"] == GPU
            and result["bundle"] == auth["screen_bundle"] and result["weights"] == auth["weights"]
            and result["stop"] is True and result["promote"] is False
            and result["eligible_for_B"] is False and result["paired_motion"] is False
            and result["next_trial"] is None and tuple(result["inputs"]) == OPENED
            and result["unexecuted"] == todo and len(todo) == 20
            and a["executed"] == 32 and a["missing"] == 64 and a["stop"] is True
            and b["executed"] == 0 and b["missing"] == 96 and b["stop"] is False
            and set(a["seeds"]) == set(FAILURE), "not the stopped four-batch field prefix")
    for seed, (tick, reason) in FAILURE.items():
        score = a["seeds"][seed]
        require(score["reject"] is True and score["action"] == "rollback" and score["passed"] == 31
                and score["unsafe"] == ["A-load-WE-3"] and score["lost"] == []
                and score["failed"] == [dict(name="A-load-WE-3", tick=tick, reason=reason)],
                "different field rollback")


def _evidence(previous, original, result, ledger, opened=OPENED):
    records = set()
    for name in opened:
        rel = Path("jobs-"+name)/"optimized/work/trials/receipt.json"
        require(not any((previous/p).is_symlink() for p in (rel, *rel.parents)), "indirect receipt")
        seal._observed(previous, name, original[name], result["inputs"][name], result)
        receipt = read(previous/rel)
        pins = set(receipt["files"].values())
        require(receipt["accepted"] is True and len(pins) == 8*len(LABELS)
                and all(SHA256.fullmatch(p) for p in pins) and records.isdisjoint(pins),
                "incomplete or reused field evidence")
        records.update(pins)
        seal._history(ledger, previous/name/"plans/public.json", "regression")


def _baseline(previous, selector, approval_sha256, development_sha256, attempt):
    require(approval_sha256 == APPROVAL and development_sha256 == DEVELOPMENT
            and selector.resolve() == previous.resolve()/"select", "different field review")
    auth = read(checked_path(selector, "approval.json", APPROVAL))
    result = read(checked_path(selector, "development-04.json", DEVELOPMENT))
    old = read(checked_path(previous, "registration.json", REGISTRATION))
    _lineage(old, attempt)
    original = _registration(previous, auth)
    todo = list(original)[len(OPENED):]
    _stopped(auth, result, todo)
    for name in todo:
        seal._unused(previous, selector, name)
        extra = previous/(name+"-verified.json")
        require(not extra.exists() and not extra.is_symlink(), "acquisition trace for "+name)
    hold = checked_path(selector, "retention.json", RETENTION)
    recipe = read(hold)
    require(recipe["criteria_version"] == recipe["stage"] == 2
            and recipe["scope"] == "prior_stage_retention" and recipe["analysis_only"] is True
            and recipe["replay_required"] is True and recipe["promote"] is False
            and recipe["parents"] == {"prev"+s: auth["weights"]["prev"+s] for s in FAILURE}
            and len(recipe["cases"]) == len(recipe["by_name"]) == 78
            and {r["name"] for r in recipe["cases"]} == set(recipe["by_name"]),
            "different historical retention panel")
    ledger = deepcopy(old["history"])
    seal._history(ledger, hold, "regression", cases=recipe["cases"])
    _evidence(previous, original, result, ledger)
    return auth, original, old, ledger


def _context(previous, selector, approval_sha256, development_sha256, history, attempt):
    auth, original, old, ledger = _baseline(previous, selector, approval_sha256,
                                             development_sha256, attempt)
    proof = dict(previous_sha256=REGISTRATION, approval_sha256=APPROVAL,
                 development_sha256=DEVELOPMENT, retention_sha256=RETENTION,
                 previous_reseal=old["reseal"], attempt=attempt, replaced={})
    if isinstance(history, dict):
        require(set(history) == set(ledger), "missing exposure category")
        for category, files in history.items():
            require(isinstance(files, (list, tuple)), "expected exposure plan paths")
            for path in files:
                seal._history(ledger, Path(path), category)
    else:
        from .go2_gen2_field_history import apply
        proof["inventory_sha256"] = apply(history, previous, old, original, ledger)
    exposed = sorted({key for sources in ledger.values() for ids in sources.values() for key in ids})
    return auth, original, dict(old, history=ledger, exposed=exposed, reseal=proof)


def _encode(data):
    return json.dumps(data, allow_nan=False).encode()


def _derive(previous, original, meta, *, opened=OPENED, seed=2700221):
    proof = meta["reseal"]
    batches = {b.name: b for b in dev.batches(proof["attempt"]) if b.name in opened}
    require(tuple(batches) == opened and all(b.seed == seed for b in batches.values()),
            "unexpected field replacement seed")
    seen = set(meta["exposed"])
    panel, files = [], {}
    for name, prior in original.items():
        split = prior[0]["split"]
        rel = f"{name}/plans/public.json"
        old_pin = meta["splits"][split][name]
        if name in batches:
            batch = batches[name]
            cases = dev.materialize(batch)
            seal._replacement(batch, cases, prior)
            require(all(c["name"] == f"A-{batch.stratum}-{c['key']}-{batch.index}"
                        and criteria(c) == RANDOM and c["tail"] == RANDOM.tail
                        and c.get("dynamic", False) is (batch.stratum == "load_arm")
                        and not c.get("switch")
                        and not {"train_block", "gen2_screen", "ablate", "robust"} & c.keys()
                        for c in cases), "wrong field profile")
            if batch.stratum == "load_arm":
                for c in cases:
                    probe = c["gen2_probe"]
                    q = probe["q"]
                    require(c["gen2_dynamic_support"] == "carriage" and c["domain"] == "gen2-arm"
                            and probe["axis"] == 0 and probe["arm"] == "axis"
                            and len(q) == 2*probe["half_ticks"]+1 <= c["n"]+1
                            and len({tuple(row[1:]) for row in q}) == 1
                            and len({row[0] for row in q}) > 1, "missing rail sweep")
            files[rel] = _encode(cases)
            pin = dev._hash(files[rel])
            proof["replaced"][name] = dict(seed=batch.seed, old_sha256=old_pin, new_sha256=pin)
            meta["splits"][split][name] = pin
        else:
            cases = prior
            files[rel] = checked_path(previous, rel, old_pin).read_bytes()
        keys = dev.inventory(cases)
        require(len(keys) == 8 and keys.isdisjoint(seen), "reused scene in "+name)
        seen.update(keys)
        if split == "A":
            panel.extend(cases)
    files["B.json"] = checked_path(previous, "B.json", meta["panel_sha256"]["B"]).read_bytes()
    files["A.json"] = _encode(panel)
    meta["panel_sha256"]["A"] = dev._hash(files["A.json"])
    return files


def build(out, *, previous, selector, approval_sha256, development_sha256, history, attempt=2):
    """Validate the draw before publishing in a fresh sibling study. Write registration last."""
    require(not out.resolve().is_relative_to(previous.resolve()), "output inside frozen field")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    _, original, meta = _context(previous, selector, approval_sha256, development_sha256,
                                  history, attempt)
    files = _derive(previous, original, meta)
    return _publish(out, files, meta)


def _publish(out, files, meta):
    out.mkdir(parents=True, exist_ok=False)
    for rel, raw in files.items():
        path = out/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
        checked_path(out, rel, dev._hash(raw))
    return dev._write(out/"registration.json", meta)


def verify(out, *, registration_sha256, previous, selector, approval_sha256, development_sha256,
           history, attempt=2):
    """Reconstruct all 32 inputs and compare the complete registration without writing."""
    checked_path(out, "registration.json", registration_sha256)
    auth, original, meta = _context(previous, selector, approval_sha256, development_sha256,
                                    history, attempt)
    for rel, raw in _derive(previous, original, meta).items():
        checked_path(out, rel, dev._hash(raw))
    require(dev._hash(_encode(meta)) == registration_sha256, "different field history or provenance")
    _registration(out, dict(auth, registration_sha256=registration_sha256))
    return registration_sha256
