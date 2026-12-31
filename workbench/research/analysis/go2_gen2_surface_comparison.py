"""Compare audited public loaded-motion panels without authorizing promotion.

The caller verifies the source receipts and the independently certified v15
weights. Compare outcomes within a run against the physically replayed parent.
Keep the original parent as a separate comparison to expose any replay drift.
"""
from .go2_gen2_credit import stats
from .go2_robust_acceptance_registry import SHA256, require
from ..experiments.go2_gen2_surface_roles import KEYS, V9
from ..support.go2_gen2_surface_transport import LOADS, STRATUM


SEEDS = tuple(sorted(tag[2:] for tag in V9 if tag.startswith("dr")))
PARENTS = {"prev"+s: V9["dr"+s] for s in SEEDS}
INPUTS = ("initial_hash", "environment_hash", "command_hash")
CORRECTIONS = ("support_ticks", "residual_torque_ticks", "residual_position_ticks")


def _row(row, base, role, mode, mass):
    m = row["transport"]
    g, servo = m["ground"], m["servo"]
    require(all(SHA256.fullmatch(row[k]) and row[k] == base[k] for k in INPUTS)
            and row["release"] == base["release"] and g["surface"] == base["transport"]["ground"]["surface"]
            and m["mode"] == mode and abs(m["load_kg"]-mass) < 1.e-7,
            "different public motion inputs")
    require(row["criteria_version"] == 2 and row["profile"] == "random"
            and row["independent"] is row["solver_free"] is True
            and row["status"] in ("PASS", "FAIL")
            and row["ticks"] == g["ticks"] == servo["torque_ticks"]+servo["position_ticks"]
            and g["fault"] == row["fault"] and servo["max_error_Nm"] <= 2.e-5
            and all(type(x) is bool for x in (m["held_bounded"], g["complete"], g["reached"]))
            and row["reached"] is m["bounded"] is (m["held_bounded"] and g["complete"] and g["reached"])
            and row["passed"] is (row["status"] == "PASS" and row["reached"]),
            "inconsistent public motion or delivery")
    if role == "base" or role.startswith("off"):
        require(servo["residual_torque_ticks"] == servo["residual_position_ticks"] == 0
                and not any(p["active"] for p in row.get("authority", {}).values())
                and all(row[k] == value for k, value in base.items() if k != "sha256"),
                "OFF differs from uncorrected motion")


def _collect(panels, version, reference=None):
    require(len(panels) == len(LOADS), "expected four surface assemblies")
    first = panels[0]
    weights = first["weights"]
    if version == 9:
        require(weights == V9, "wrong v9 panel actors")
    else:
        require(set(weights) == set(V9) | set(PARENTS)
                and all(weights[k] == pin for k, pin in PARENTS.items())
                and all(SHA256.fullmatch(weights[k]) for k in V9), "wrong v15 actors or parents")
    roles = {name: {} for name in ("base", *sorted(weights), *("off"+s for s in SEEDS))}
    for index, ((mode, mass), panel) in enumerate(zip(LOADS, panels)):
        require(type(panel["panel"]) is int and panel["panel"] == index and panel["version"] == version
                and panel["public_only"] is panel["analysis_only"] is True
                and panel["training"] is panel["promote"] is False
                and SHA256.fullmatch(panel["bundle"]) and panel["bundle"] == first["bundle"]
                and panel["weights"] == weights and set(panel["records"]) == {STRATUM},
                "mixed public assemblies or execution bundles")
        records = panel["records"][STRATUM]
        names = [f"surface3-carry-{index}-{key}" for key in KEYS]
        require(set(records) == set(roles) and all(set(r) == set(names) for r in records.values()),
                "incomplete public comparison")
        for name in names:
            base = records["base"][name]
            if reference is not None:
                prior = reference["base"][name]
                require(all(prior[k] == base[k] for k in (*INPUTS, "release"))
                        and prior["transport"]["ground"]["surface"] == base["transport"]["ground"]["surface"],
                        "changed physical case between v9 and v15")
            for role, group in roles.items():
                row = records[role][name]
                _row(row, base, role, mode, mass)
                group[name] = row
    return roles


def _summary(rows):
    return dict(executed=len(rows), passed=sum(x["passed"] for x in rows.values()),
                exposed=sum(x["reached"] for x in rows.values()),
                unexposed=[k for k, x in rows.items() if not x["reached"]],
                failures=[k for k, x in rows.items() if not x["passed"]],
                faults={k: x["fault"] for k, x in rows.items() if x["fault"]},
                corrections={k: sum(x["transport"]["servo"][k] for x in rows.values())
                             for k in CORRECTIONS})


def _paired(rows, control):
    return dict(stats(rows, control),
                both_failed=[k for k, x in rows.items() if not (x["passed"] or control[k]["passed"])],
                exposure_gained=[k for k, x in rows.items() if x["reached"] and not control[k]["reached"]],
                exposure_lost=[k for k, x in rows.items() if not x["reached"] and control[k]["reached"]])


def _report(panels, roles):
    by_seed = {}
    for seed in SEEDS:
        dr = roles["dr"+seed]
        controls = ["off"+seed, "nom"+seed]
        if "prev"+seed in roles:
            controls.append("prev"+seed)
        by_seed[seed] = dict(
            controls={name: _paired(dr, roles[name]) for name in controls},
            effect={key: sum(r["effect"][key] for r in dr.values())
                    for key in ("applied", "next_tick", "load_changed")},
            passed_with_next_tick=[k for k, r in dr.items() if r["passed"] and r["effect"]["next_tick"]])
    return dict(weights=dict(panels[0]["weights"]), bundle=panels[0]["bundle"],
                roles={k: _summary(v) for k, v in roles.items()}, by_seed=by_seed)


def compare(previous, current):
    """Use all 32 scenes per role, including missed loads and aborted motions."""
    old = _collect(previous, 9)
    new = _collect(current, 15, old)
    replay = {"base": "base", **{"prev"+s: "dr"+s for s in SEEDS}}
    return dict(analysis_only=True, public_only=True, training=False, promote=False,
                previous=_report(previous, old), current=_report(current, new),
                replay_vs_original={k: _paired(new[k], old[v]) for k, v in replay.items()},
                dr_vs_original={s: _paired(new["dr"+s], old["dr"+s]) for s in SEEDS})
