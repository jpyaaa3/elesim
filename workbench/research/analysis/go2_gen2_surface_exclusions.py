"""Assemble the exclusion ledger for the first v15 development registration.

Public diagnostics can be inventoried in advance. The complete ledger requires
the independent stage-two promotion and the finished v15 public comparisons.
Only physical inputs are counted. This file never authorizes a rollout.
"""
from pathlib import Path

from .go2_gen2_stage_two_admission import _registration
from .go2_gen2_surface_screen import certified_weights
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from ..support.go2_gen2_stage_two_development import scene_id
from ..support.go2_gen2_surface_admission import (
    BUFFER_PREFLIGHT, JOINT_PREFLIGHT, FIELD_REGISTRATION, _finished, _receipt, _replacement_registration, _review,
)
from ..support.go2_gen2_surface_field_source import BY_BRAKE
from ..support.go2_gen2_surface_history import paired_maps, training_inputs
from ..support.go2_gen2_surface_public import RECORD, actors
from ..support.go2_gen2_surface_schedule import SEEDS, UPDATES, _nominal

HISTORY = "4f0399fe0770fb5e4fbeaa141838e44a94307d93a6125ef7bad624b5e785ee82"
PRIOR = "7cacd95c73691aebbab077283f108252b11ee77bb37a63f4e1e7215ad318caeb"
PROBES = {
    "sweep276": "bf4c948f13ea42b61e9c67d5fd24c1af09a71e76ccdaec4b168ecc39f8170e4c",
    "uniform279": "69b2fc5df8a3400ca551ebc278231be6923ef6fe0c61a1a673ad09bceae7090a",
}
KEEP = "eac95e4727649fd8b7af6ac8c3f8fd3a454b83e2a5b314a5f857acc7675103d6"
SCREEN = "cc1a54fc4ba934c8568865a064c97c0b5edcab748e953369ce17b7da614ced4d"
APPROVAL = "c8a0666cdcdfb44ab81e1290b63057e1110a7e298ce4159603f17b066477ffbb"
JOINT_KEEP = "8beae2088e87e96e6a5a2a5e98a5f66a5aaac922b869bc0fc62c154b6b015aca"
JOINT_SCREEN = "e9b531fa9cf0659b188b4ff28770d994fb380a9a45b2ad3cdca979cf8e93321f"
BUFFER_KEEP = "153d6bccf6e1d3a88371fc62b4b9cd8b2ef55192d6449bd52d79e4ed891e3adc"
BUFFER_SCREEN = "085a253fe58125fbc7d58aaea16ce64a9b60e8b8e79a70c8c6c5f0ea38da34e9"


def _probes(root, tag, pin):
    folder = root/("v2-"+tag)
    _finished(folder)
    receipts = _receipt(folder, "review.ok", pin=pin)
    result = []
    for i in (0, 1):
        key = f"probe{i}"
        trial = tag+str(i)
        files = _receipt(folder, key+".ok", pin=receipts[key+".ok"])
        plan = read(root/trial/"plans/d2.json")
        report = read(folder/(key+".json"))
        require(report["analysis_only"] is True and report["promote"] is False
                and report["plan"] == files[f"../{trial}/plans/d2.json"]
                and {c["scene"] for c in plan} == {r["scene"] for r in report["results"].values()},
                "unmatched public four-axis diagnostic")
        result.append(plan)
    return result


def reserved(root):
    """This partial ledger is available before training or promotion."""
    prior = read(checked_path(root, "v2-audit231/prior.json", PRIOR))
    train = training_inputs(root, HISTORY)
    grip = paired_maps(*(_probes(root, name, pin) for name, pin in PROBES.items()))
    return dict(training=train, prior=sorted(prior), grip4=grip,
                excluded=sorted(set(prior).union(train["excluded"], grip)),
                scope="partial exclusion list only", executed=False, promote=False)


def _series(rows, cases, branch):
    expected = cases+cases[:4]
    require(len(rows) == 2*len(expected), "missing training sign or replacement")
    result = []
    for i, case in enumerate(expected):
        source = _nominal(case) if branch.startswith("nom") else case
        target = scene_id(source)
        pair = rows[2*i:2*i+2]
        for sign, row in zip((1, -1), pair, strict=True):
            require(row["branch"] == branch and row["pair_index"] == i
                    and row["robust"]["sign"] == sign and row["scene"] == target == scene_id(row),
                    "different signed physical input")
        require(pair[0]["robust"]["noise"] == pair[1]["robust"]["noise"], "unmatched noise pair")
        if i < len(cases):
            result.append(target)
    return result


def _trained(root, training, audit):
    """Bind each collapsed scene to the signed plans covered by the CPU replay."""
    actual = {"dr": [], "nom": []}
    inputs = {}
    field = audit["brake"]
    first, later = {"first248": ("surface255", "chain270"),
                    "joint413": ("surface419", "chain425"),
                    "buffer370": ("surface375", "chain384")}[field]
    for name, blocks, pin in ((first, UPDATES[:2], audit["early"]),
                              (later, UPDATES[2:], audit["later"])):
        folder = root/("v2-"+name)
        _finished(folder)
        updates = _receipt(folder, "updates.ok", pin=pin)
        for seed in SEEDS:
            for block in blocks:
                stem = str(seed)+"-"+block.name
                filename = stem+".ok"
                files = _receipt(folder, filename, pin=updates[filename])
                source = "v2-audit231/"+stem+".json"
                cases = read(checked_path(root, source, training["sources"][source]))
                for kind in actual:
                    branch = kind+str(seed)
                    rel = f"surface-{field}-{block.name}-{branch}/plans/d2.json"
                    inputs[rel] = files["../"+rel]
                    planned = read(checked_path(root, rel, inputs[rel]))
                    actual[kind].extend(_series(planned, cases, branch))
    require(len(inputs) == 24 and all(len(rows) == 104 and sorted(set(rows)) == training[k]
                                      for k, rows in actual.items()), "different training inventory")
    return inputs


def _check_replaced(registration, development):
    """Old scene IDs remain excluded even when their batch name is reused."""
    replaced = registration["reseal"]["replaced"]
    old = registration["history"]["regression"]
    require(len(replaced) == 5 and all(
        item["old_sha256"] in old and len(old[item["old_sha256"]]) == 8
        and item["new_sha256"] == registration["splits"]["A"].get(name)
        for name, item in replaced.items()), "missing replacement evidence")
    opened = {scene for item in replaced.values() for scene in old[item["old_sha256"]]}
    require(len(opened) == 40 and opened.issubset(registration["exposed"])
            and opened.isdisjoint(development), "missing or repeated disclosed scene")


def _prior_field(root, pin, brake, admission):
    keep = root/BY_BRAKE[brake].retention
    _finished(keep)
    keep_pin = {"joint413": JOINT_KEEP, "buffer370": BUFFER_KEEP, "first248": KEEP}[brake]
    _receipt(keep, "preflight.ok", pin=keep_pin)
    pins = _receipt(keep, "review.ok", pin=pin)
    recipe = read(checked_path(keep, "recipe.json", pins["recipe.json"]))
    prior, seal_name = {"first248": ("field248", "v2-seal254"), "buffer370": ("field370", "v2-seal374"),
                        "joint413": ("field413", "v2-seal417")}[brake]
    field = root.with_name("go2-gen2-v2-"+prior)
    seal = root/seal_name
    registration_pin = FIELD_REGISTRATION
    if brake == "joint413":
        registration_pin = _replacement_registration(root, "v2-bank415", JOINT_PREFLIGHT)
    elif brake == "buffer370":
        registration_pin = _replacement_registration(root, "v2-bank372", BUFFER_PREFLIGHT)
    approval, promotion = _review(field, field/"select", seal, admission)
    require(approval["registration_sha256"] == registration_pin == recipe["registration_sha256"]
            and approval["screen"] == brake+"arm" and recipe["approval_sha256"] == admission
            and recipe["promotion_sha256"] == promotion and recipe["replay_required"] is True
            and recipe["promote"] is False, "different field study")
    panels = _registration(field, approval)
    registration = read(checked_path(field, "registration.json", registration_pin))
    development = sorted(c["scene"] for rows in panels.values() for c in rows)
    if brake != "first248":
        _check_replaced(registration, development)
    retain = sorted(scene_id(c) for c in recipe["cases"])
    require(len(development) == 192 and len(retain) == len(set(retain)) >= 78,
            "missing development or retention history")
    return dict(history=registration["exposed"], field=development, retention=retain)


def exclusions(root, *, keep_pin, screen_pin, brake="first248"):
    """Combine independently reviewed records. Keep separate source counts."""
    require(brake in BY_BRAKE, "unknown exclusion study")
    study = BY_BRAKE[brake]
    screen = root/study.comparison
    cert = root/study.certificate
    _finished(screen)
    expected = {"first248": SCREEN, "buffer370": BUFFER_SCREEN, "joint413": JOINT_SCREEN}[brake]
    _receipt(screen, "preflight.ok", pin=expected)
    proof = _receipt(screen, "review.ok", pin=screen_pin)
    report = read(checked_path(screen, "screen.json", proof["screen.json"]))
    require(report["public_only"] is True and report["screen_passed"] is True
            and report["observed_both_seeds"] is True and report["promote"] is False
            and report["executed"] == len(set(report["scenes"])) == 96 and report["missing"] == 0
            and report["physical_runs"] == 864 and report["replay"] == proof[f"../{cert.name}/review.ok"],
            "not a complete public screen")
    paths = actors(root, report["controller"])
    weights = certified_weights(read(checked_path(cert, RECORD, report["receipt"])))
    audit = read(cert/"audit.json")
    admission = audit["admission"]
    require((admission == APPROVAL if brake == "first248" else
             report["controller"] == {"buffer370": "toe370", "joint413": "toe413"}[brake])
            and audit["brake"] == brake
            and report["weights"] == weights == {k: fingerprint(Path(v)) for k, v in paths.items()},
            "different verified actors")
    held = _prior_field(root, keep_pin, brake, admission)
    inputs = reserved(root)
    sources = _trained(root, inputs["training"], audit)
    groups = dict(held, diagnostics=inputs["excluded"], public=report["scenes"])
    return dict(stage=3, criteria_version=2, groups=groups, excluded=sorted(set().union(*groups.values())),
                training_plans=sources, approval=admission, weights=weights, controller=report["controller"],
                review_sha256=dict(screen=screen_pin, retention=keep_pin), analysis_only=True,
                promote=False, final_accepted=False)
