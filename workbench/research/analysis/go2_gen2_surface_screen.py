"""Joint review of the public v15 gripper, enclosure and unloaded screens.

The caller authenticates the immutable acquisition manifests and replays.
Every group retains its own 16-scene denominator. A missing group after an
early stop is not a success. Nothing here opens development or sealed data.
"""
from .go2_gen2_credit import stats
from .go2_gen2_second_gate import inspect
from .go2_gen2_surface_comparison import INPUTS, SEEDS, V9, PARENTS, compare
from .go2_gen2_surface_free_audit import _timing
from .go2_robust_acceptance_registry import SHA256, require
from ..experiments.go2_gen2_surface_roles import KEYS
from ..support.go2_gen2_stage_two_development import scene_id
from ..support.go2_gen2_surface_transport import STRATUM
from ..support.go2_gen2_surface_unloaded import STRATA


def certified_weights(receipt):
    """Keep both old actors alongside the four independently replayed v15 files."""
    require(isinstance(receipt, dict) and set(receipt) == {"version", "parents", "weights"}
            and receipt["version"] == 15
            and receipt["parents"] == {"dr"+seed: V9["dr"+seed] for seed in SEEDS},
            "wrong training parents")
    current = receipt["weights"]
    require(isinstance(current, dict) and set(current) == set(V9)
            and all(isinstance(pin, str) and SHA256.fullmatch(pin) for pin in current.values()),
            "incomplete training branches")
    previous = {"prev"+seed: receipt["parents"]["dr"+seed] for seed in SEEDS}
    require(previous == PARENTS and current.keys().isdisjoint(previous), "ambiguous actor labels")
    return {**current, **previous}


def _verify(row, base, case, role):
    name = case["name"]
    t = row["transport"]
    ground, servo = t["ground"], t["servo"]
    require(all(row[k] == base[k] and SHA256.fullmatch(row[k]) for k in INPUTS)
            and row["release"] == case["n"] and case["tail"] == 300
            and ground["surface"] == case["gen2_surface"]
            and ground["ticks"] == row["ticks"] == servo["torque_ticks"] + servo["position_ticks"]
            and row["fault"] == ground["fault"]
            and ground["complete"] is (not row["fault"] and row["ticks"] == case["n"] + 300)
            and row["reached"] is t["bounded"]
            and row["status"] in ("PASS", "FAIL") and row["passed"] is (row["reached"] and row["status"] == "PASS")
            and servo["max_error_Nm"] <= 2.e-5, "inconsistent public surface trace " + name)
    if ground["boundary"]:
        require(ground["reached"] is False or bool(ground["transitioned_feet"]),
                "no loaded boundary transition")
    if role == "base" or role.startswith("off"):
        require(servo["residual_torque_ticks"] == servo["residual_position_ticks"] == 0
                and not any(x["active"] for x in row.get("authority", {}).values())
                and all(row[k] == value for k, value in base.items() if k != "sha256"),
                "OFF differs from D2")
    if row["passed"]:
        require(ground["complete"] is True and ground["reached"] is True
                and max(row["roll"], row["pitch"]) <= 15.
                and 100 <= row["final_hold"] <= 301,
                "inconsistent random motion pass")
    if case["stratum"] == "friction_reverse":
        rev = t["reverse"]
        require(rev is not None and rev["switch_tick"] == case["switch"][0][0],
                "wrong reversal clock")


def _witness(row):
    e = row["effect"]
    write = e["first_write"]
    if e["next_tick"]:
        require(e["applied"] is True and type(write) is int and 0 <= write < row["ticks"]
                and e["first_response"] == write+1, "motor response clock")
    return bool(row["passed"] and e["next_tick"]
                and any(x["active"] for x in row["authority"].values()))


def _group(panels, cases, expected, seen):
    records = {}
    for panel, rows, (stratum, index) in zip(panels, cases, expected, strict=True):
        require(panel["version"] == 15 and panel["panel"] == index
                and panel["training"] is panel["promote"] is False
                and panel["public_only"] is panel["analysis_only"] is True
                and set(panel["records"]) == {stratum}
                and tuple(x["key"] for x in rows) == KEYS, "wrong surface batch")
        actors = panel["records"][stratum]
        expected_roles = {"base", *panel["weights"], *("off"+s for s in SEEDS)}
        names = {x["name"] for x in rows}
        require(set(actors) == expected_roles and len(names) == 8
                and all(set(r) == names for r in actors.values()), "missing actor or scene")
        if stratum != STRATUM:
            require(panel["stratum"] == stratum and panel["timing"] == {
                role: _timing({c["name"]: data[c["name"]] for c in rows})
                for role, data in actors.items()}, "different reversal report")
        for case in rows:
            name = case["name"]
            require(case["stratum"] == stratum and case["scene"] == scene_id(case)
                    and case["scene"] not in seen and name not in records,
                    "unbound or repeated physical scene")
            seen.add(case["scene"])
            roles = {role: data[name] for role, data in actors.items()}
            for role, row in roles.items():
                _verify(row, roles["base"], case, role)
            records[name] = (case["key"], roles)
    result = inspect(records)
    require(result["executed"] == 16 and result["missing"] == 0, "short screening group")
    result.pop("eligible_for_A")
    return result, {k: rows for k, (_, rows) in records.items()}


def review(previous, loaded, free, plans, weights):
    """Return the paired evidence, including the first rejected unloaded group."""
    require(len(loaded) == len(previous) == 4 and len(free) in (2, 4, 6, 8)
            and set(weights) == set(V9) | set(PARENTS)
            and all(weights[k] == v for k, v in PARENTS.items())
            and all(SHA256.fullmatch(pin) for pin in weights.values()),
            "incomplete or unpaired v15 evidence")
    comparison = compare(previous, loaded)
    studies = [*loaded, *free]
    require(len(plans) == len(studies) and set(plans) == {v["trial"] for v in studies}
            and all(v["weights"] == weights for v in studies)
            and len({v["bundle"] for v in free}) == 1 and SHA256.fullmatch(free[0]["bundle"]),
            "different public weights, trials or free bundles")
    # Match the predetermined paired load levels and each steady/reversal pair.
    seen, records, decisions = set(), {}, {}
    for j in range(0, len(studies), 2):
        pair = studies[j:j+2]
        expected = ([(STRATUM, j), (STRATUM, j+1)] if j < 4
                    else [(kind, (j-4)//2) for kind in STRATA])
        key = "carry"+str(j//2) if j < 4 else "free"+str((j-4)//2)
        result, rows = _group(pair, [plans[p["trial"]] for p in pair], expected, seen)
        require(not records.keys() & rows.keys(), "repeated trial label")
        records.update(rows)
        decisions[key] = result
        if j >= 4 and result["stop"]:
            require(j+2 == len(studies), "unloaded stream continued past rejection")
    require(len(free) == 8 or result["stop"], "unexplained incomplete screen")
    seeds = {}
    for seed in SEEDS:
        dr = "dr" + seed
        actual = {k: r[dr] for k, r in records.items()}
        paired = {tag: stats(actual, {k: r[tag] for k, r in records.items()})
                  for tag in ("prev"+seed, "off"+seed, "nom"+seed)}
        witnesses = [k for k, row in actual.items() if _witness(row)]
        failed = {k: dict(tick=x["first_violation"], reason=x["reason"], fault=x["fault"],
                          reached=x["reached"], hold=x.get("final_hold"))
                  for k, x in actual.items() if not x["passed"]}
        reversals = {k: x["transport"]["reverse"] for k, x in actual.items()
                     if x["transport"].get("reverse") is not None}
        seeds[seed] = dict(reversals=len(reversals),
                           no_dispatch=[k for k, r in reversals.items() if r["dispatch_tick"] is None],
                           no_response=[k for k, r in reversals.items() if r["response_tick"] is None],
                           passed=len(actual)-len(failed), failed=failed,
                           paired=paired, physical_response=witnesses,
                           lost_original=comparison["dr_vs_original"][seed]["lost"])
    stop = any(d["stop"] for d in decisions.values())
    return dict(stage=3, version=15, public_only=True, analysis_only=True, training=False,
                promote=False, final_accepted=False, groups=decisions, seeds=seeds,
                weights=weights, scenes=sorted(seen), executed=len(records), missing=96-len(records),
                physical_runs=9*len(records), screen_passed=not stop and len(records) == 96,
                observed_both_seeds=all(s["physical_response"] for s in seeds.values()))
