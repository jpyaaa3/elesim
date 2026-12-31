"""Join the two independently replayed stage-three studies without opening data.

The caller authenticates the physical records, histories, registrations and
review files. Both pins are SHA256 of the original frozen binding.json bytes.
An eligible result is evidence for a separate promotion decision only.
"""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import PurePosixPath

from .go2_gen2_panels import COMMANDS, STRATA
from .go2_gen2_stage_two_admission import ACTORS, LABELS
from .go2_gen2_stage_two_review import KEEP, METRICS
from .go2_gen2_surface_comparison import PARENTS, SEEDS
from .go2_gen2_surface_field_admission import _identity
from .go2_gen2_surface_field_gate import SIZE, WIDTH, _action
from .go2_robust_acceptance_registry import SHA256, digest, require
from ..support.go2_gen2_stage_two_dispatch import GPUS
from ..support.go2_gen2_surface_field_registration import batches
from ..support.go2_gen2_surface_keep_registration import replay_for


def _frozen(value):
    # frozen() preserves insertion order. In contrast the field replay's
    # "binding" is a canonical object digest, not the file fingerprint.
    return sha256((json.dumps(value, indent=2, allow_nan=False)+"\n").encode()).hexdigest()


def _unique(values):
    require(isinstance(values, list) and len(values) == len(set(values))
            and all(isinstance(x, str) and x for x in values), "invalid or repeated evidence")
    return set(values)


def _bind(field, keep, fb, kb, field_pin, keep_pin):
    require(_frozen(fb) == field_pin == kb["field"] == keep["field"]
            and _frozen(kb) == keep_pin == keep["binding"]
            and field["binding"] == digest(fb), "unrelated study bindings")
    a, b = fb["device"], kb["device"]
    replay = replay_for(fb["controller"])
    require(a["controller"] == b["controller"] == replay.tag
            and a["screen"] == replay.study.screen and b["screen"] == replay.screen
            and GPUS[a["gpu_uuid"]] == replay.study.gpu and GPUS[b["gpu_uuid"]] == replay.gpu
            and fb["actors"] == kb["actors"] and fb["paths"] == kb["paths"]
            and set(fb["paths"]) == ACTORS
            and fb["training"] is kb["training"] is fb["promote"] is kb["promote"] is False,
            "different actors, controller or acquisition devices")
    identity = _identity(a, fb["history"])
    weights = identity["weights"]
    require(all(field[k] == v for k, v in identity.items())
            and all(weights[tag] == pin for tag, pin in PARENTS.items())
            and weights == b["weights"] == keep["weights"] and keep["bundle"] == b["screen_bundle"]
            and all(SHA256.fullmatch(pin) for pin in (kb["keep"], fb["actors"]))
            and all(SHA256.fullmatch(b[k]) and b[k] != a[k] for k in
                    ("screen_bundle", "registration_sha256", "receipt_sha256")),
            "changed review identity or reused physical bundle")
    for role, path in fb["paths"].items():
        target = "dr"+role[4:]+"-v9.npz" if role.startswith("prev") else role+"-v15.npz"
        require(PurePosixPath(path).is_absolute() and PurePosixPath(path).name == target,
                "wrong checkpoint generation")
    for report in (field, keep):
        require(report["stage"] == 3 and report["criteria_version"] == 2
                and report["analysis_only"] is True and report["promote"] is False
                and report["final_accepted"] is False and type(report["stop"]) is bool,
                "wrong scope or prior approval")
    require(keep["split"] == "retention" and keep["independently_rescored"] is True
            and keep["field_review_required"] is field["retention_required"] is True
            and field["public_only"] is field["training"] is False,
            "missing independent retention or development review")


def _prefix(report, binding, order):
    inputs, prefix = report["inputs"], report["prefix"]
    n = len(inputs)
    require(0 < n <= len(order) and list(inputs) == order[:n]
            and len(prefix) == n+1 and prefix[0] == binding["first"]
            and report["physical_runs"] == len(LABELS)*report["executed"],
            "unbound or incomplete decision sequence")
    pins = _unique(prefix + list(inputs.values()))
    require(all(SHA256.fullmatch(pin) for pin in pins), "invalid approval or transport pin")
    return n, pins


def _pairs(row, seed, n, *, retention):
    """Motion deltas are paired only on common successes. Nominal is diagnostic."""
    paired = row["comparisons"]
    controls = ("base", "off"+seed, "prev"+seed, "nom"+seed)
    require(set(paired) == set(controls) and paired["base"] == paired["off"+seed],
            "missing control or OFF differs from D2")
    protected, failures, recoveries = set(), set(), set()
    for tag in controls:
        record = paired[tag]
        lost, gained = _unique(record["lost"]), _unique(record["recovered"])
        common = record["common"]
        require(type(common) is int and common >= 0 and common+len(gained) == row["passed"]
                and len(lost) <= n-row["passed"], "invalid paired denominator")
        for label in ("median_delta", "worst_delta"):
            delta = record[label]
            require(set(delta) == (set(METRICS) if common else set())
                    and all(type(v) in (float, int) and isfinite(v) for v in delta.values()),
                    "missing paired motion delta")
        failures.update(lost)
        recoveries.update(gained)
        if tag != "nom"+seed:
            protected.update(lost)
    require(not failures.intersection(recoveries) and len(recoveries) <= row["passed"]
            and len(failures) <= n-row["passed"], "inconsistent recovery identities")
    if retention:
        require(failures <= row["failed"].keys() and recoveries.isdisjoint(row["failed"]),
                "unmatched retention loss")
    else:
        require(all(SHA256.fullmatch(v) for v in failures | recoveries)
                and len(protected) == len(row["lost"]), "unmatched development loss")
    return protected


def _field_seed(row, seed, cases):
    n = len(cases)
    failed = _unique([x["name"] for x in row["failed"]])
    unsafe, lost = _unique(row["unsafe"]), _unique(row["lost"])
    responses = _unique(row["physical_response"])
    require(unsafe | lost <= failed <= cases.keys() and responses <= cases.keys()-failed
            and row["responded"] == len(responses) and row["passed"] == n-len(failed),
            "wrong development outcomes or physical response")
    misses = []
    for i, (label, keys) in enumerate((("direction", COMMANDS), ("stratum", STRATA[3]))):
        attempted = Counter(value[i] for value in cases.values())
        bad = Counter(cases[name][i] for name in failed)
        counts = {k: dict(executed=attempted[k], passed=attempted[k]-bad[k]) for k in keys}
        require(row[label] == counts and row["failed_by_"+label] == dict(bad),
                "different direction or stratum counts")
        misses.append(bad)
    _pairs(row, seed, n, retention=False)
    action = _action(n, unsafe, lost, failed, *misses, responses)
    require(row["action"] == action and row["reject"] is (action not in ("motion_pass", "continue")),
            "different stage-three action")
    return dict(executed=n, passed=row["passed"], safe_and_stand=n-len(unsafe),
                unsafe=row["unsafe"], failed=row["failed"], lost=row["lost"],
                responded=len(responses), physical_response=row["physical_response"],
                comparisons=row["comparisons"], action=action,
                direction=row["direction"], stratum=row["stratum"])


def _field(field, fb):
    order = list(batches())
    names = [batch.name for batch in order]
    count, pins = _prefix(field, fb, names)
    require(field["approval_pins"] == {f"approvals/{i:02d}.json": pin
            for i, pin in enumerate(field["prefix"])} and field["unexecuted"] == names[count:]
            and field["executed"] == count*WIDTH and set(field["splits"]) == {"A", "B"},
            "missing development decisions")
    results = {s: {} for s in SEEDS}
    stopped = False
    for split in "AB":
        cases = {}
        for batch in order[:count]:
            if batch.split == split:
                label = "carry" if batch.stratum == "friction_load_arm" else batch.stratum
                for key in COMMANDS:
                    cases[f"surface3-{split}-{label}-{batch.index}-{key}"] = key, batch.stratum
        panel = field["splits"][split]
        require((not stopped or not cases) and panel["executed"] == len(cases)
                and panel["missing"] == SIZE-len(cases) and panel["promote"] is False
                and set(panel["seeds"]) == set(SEEDS), "incomplete split or continued after rejection")
        for seed in SEEDS:
            results[seed][split] = _field_seed(panel["seeds"][seed], seed, cases)
        reject = any(r["reject"] for r in panel["seeds"].values())
        require(panel["stop"] is reject, "changed split outcome")
        stopped |= reject
    boundary = not stopped and field["executed"] == SIZE
    passed = not stopped and count == len(names)
    require((stopped or boundary or passed) and field["stop"] is stopped
            and field["can_enter_B"] is boundary
            and field["motion_passed"] is field["paired_motion"] is passed
            and field["next_action"] == ("stop" if stopped else "evaluate_B" if boundary else "retention"),
            "wrong A/B review outcome")
    return results, pins


def _retention(report, kb):
    order = kb["order"]
    require(order == [f"keep3-{i:03d}" for i in range(len(order))], "wrong retention order")
    count, pins = _prefix(report, kb, order)
    n, total, missing = report["executed"], report["total"], report["missing"]
    # Union of the historical set, two weakest per split and direction, and
    # every unique recovery. Its exact size is a property of the frozen recipe.
    minimum = KEEP + 2*2*len(COMMANDS)
    require(minimum <= total <= KEEP+2*SIZE and n+missing == total and count <= n <= WIDTH*count
            and len(order)-count <= missing <= WIDTH*(len(order)-count)
            and set(report["seeds"]) == set(SEEDS) and report["next_trial"] is None,
            "wrong retention denominator")
    for seed in SEEDS:
        row = report["seeds"][seed]
        failed = row["failed"]
        unsafe, historical = _unique(row["unsafe"]), _unique(row["historical_lost"])
        require(minimum <= row["previous_required"] <= total and row["passed"] == n-len(failed)
                and _unique(row["stand_failed"]) <= unsafe <= failed.keys()
                and row["safe_and_stand"] == n-len(unsafe), "wrong prior obligation or safety count")
        losses = historical | _pairs(row, seed, n, retention=True)
        require(losses <= failed.keys() and row["lost"] == {k: failed[k] for k in losses}
                and row["reject"] is bool(losses or unsafe)
                and len(failed)-len(historical) <= total-row["previous_required"],
                "changed prior success or rejection")
    reject = any(x["reject"] for x in report["seeds"].values())
    require(report["stop"] is reject and report["retained"] is (not reject) and (reject or not missing),
            "incomplete retention review")
    return pins


def summarize(field_review, retention_review, field_binding, retention_binding, *, field_pin, keep_pin):
    """Validate both reviewed prefixes. Contradictions are not policy failures."""
    field, keep = field_review, retention_review
    try:
        _bind(field, keep, field_binding, retention_binding, field_pin, keep_pin)
        seeds, pins = _field(field, field_binding)
        require(pins.isdisjoint(_retention(keep, retention_binding)), "reused study evidence")
    except (TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError("malformed stage-three evidence") from exc
    executed = field["executed"]+keep["executed"]
    for seed, row in seeds.items():
        kept = row["retention"] = dict(keep["seeds"][seed], executed=keep["executed"])
        row["executed"] = executed
        row["passed"] = sum(row[s]["passed"] for s in ("A", "B", "retention"))
        row["responded"] = sum(row[s]["responded"] for s in "AB")
        row["safe_and_stand"] = sum(row[s]["safe_and_stand"] for s in ("A", "B", "retention"))
        # Both gates require a full horizon for safety. An unsafe trial may
        # have aborted or run to the end, which only its raw record can show.
        row["completed_at_least"] = row["safe_and_stand"]
        row["completed"] = executed if row["safe_and_stand"] == executed else None
        row["lost"] = sum(len(row[s]["lost"]) for s in ("A", "B", "retention"))
        row["recovered"] = {tag: sum(len(row[s]["comparisons"][tag]["recovered"])
                                    for s in ("A", "B", "retention")) for tag in kept["comparisons"]}
        row["eligible"] = all(row[s]["action"] == "motion_pass" for s in "AB") and (
            not keep["missing"] and not kept["reject"])
    proof = dict(field_binding=field_pin, retention_binding=keep_pin, field_review=_frozen(field),
                 retention_review=_frozen(keep), actors=field_binding["actors"],
                 history=field_binding["history"], keep=retention_binding["keep"],
                 field_bundle=field["bundle"], retention_bundle=keep["bundle"])
    eligible = field["paired_motion"] and keep["retained"] and all(r["eligible"] for r in seeds.values())
    return dict(stage=3, version=15, criteria_version=2, controller=field["controller"],
                weights=field["weights"], seeds=seeds, evidence=proof, fingerprint=digest(proof),
                executed=executed, total=2*SIZE+keep["total"],
                physical_runs=field["physical_runs"]+keep["physical_runs"],
                paired_motion=field["paired_motion"], retained=keep["retained"],
                stop=field["stop"] or keep["stop"], eligible_for_promotion=eligible,
                analysis_only=True, training=False, promote=False, final_accepted=False)
