"""Exact training ledger. No evaluation or promotion decision lives here."""


def allocation_proof(plan, records, files, primary_count, budget):
    """Only a recorded protection stop may spend a pre-registered reserve."""
    if not (0 < primary_count <= len(records) <= len(plan)
            and sum(c["n"] + c["tail"] for c in plan[:primary_count]) == budget
            and len({c["name"] for c in plan}) == len(plan)):
        raise ValueError("unregistered training count or budget")
    total = stopped = reserve = cuts = 0
    fourth = any(c.get("credit_version") == 4 for c in plan)
    if fourth:
        from ..experiments.go2_gen2_credit_clock import verify_impact_update
        verify_impact_update(plan)
        if primary_count != len(plan)-8:
            raise ValueError("unregistered impact reserve")
    for i, (c, row) in enumerate(zip(plan, records)):
        name = c["name"]
        horizon = c["n"] + c["tail"]
        limit = min(horizon, budget - total)
        steps = row["steps"]
        fault = row["fault"]
        early = (fourth and type(steps) is int and "gen2_impacts" in c
                 and steps > c["gen2_impacts"]["events"][0]["start"])
        if (c["split"] != "train" or c["train_budget"] != budget
                or name != row["name"] or not row["sha256"]
                or files.get(name + ".npz") != row["sha256"]
                or not files.get(name + ".credit.npz")
                or type(steps) is not int or not 0 < steps <= limit
                or fault not in ("", "body_envelope", "lost_support", "unloaded_stand")
                or row["budget_cut"] is not (not fault and steps < horizon)
                or (not fault and steps != limit)
                or (fault and steps <= c["n"] and not early)):
            raise ValueError("unverified training clock or protection stop")
        if fault == "unloaded_stand":
            # The ledger can check the registered ramp and hold timing only.
            # prefix_clock verifies the triggering sample against the raw trace.
            if c.get("credit_version") not in (3, 4) or steps < c["n"]+26:
                raise ValueError("unregistered hold interruption")
            if not fourth:
                from ..experiments.go2_gen2_credit_clock import contract
                contract(c)
        if i >= primary_count:
            reserve += steps
        elif fault:
            stopped += horizon - steps
        cuts += int(row["budget_cut"])
        total += steps
    if total != budget or reserve != stopped:
        raise ValueError("unbalanced training reserve")
    return dict(planned_ticks=budget, executed_ticks=total, reserve_ticks=reserve,
                protected=sum(bool(t["fault"]) for t in records), time_limits=cuts,
                episodes=len(records), training_only=True, promote=False)
