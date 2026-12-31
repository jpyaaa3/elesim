"""Pick one shared mechanical support for a *public* loaded actor comparison.

Only paired D2 practice data can influence this choice. The reference is
the selected brake without toe or pitch changes on the same device. This
does not open a training, development or promotion gate.
"""
from .go2_robust_acceptance_registry import require


def choose(report, field):
    require(field in ("first248", "smooth248") and report["mode"] == "both"
            and report["analysis_only"] is True and report["training"] is report["promote"] is False,
            "expected D2 practice only")
    tags = [k+"259"+field[0] for k in ("reach", "toe", "level")]
    prior = ("basis238", "gap257")
    require(set(report["studies"]) == {*prior, *tags}
            and len({report["studies"][t]["gpu"] for t in ("gap257", *tags)}) == 1,
            "incomplete or unmatched D2 candidates")
    records = report["records"]
    require(set(records) == {f"{i}-{key}" for i in range(4)
                             for key in "WQ WE SQ SE AQ AE DQ DE".split()}
            and len({r["scene"] for r in records.values()}) == 32, "missing practice cases")

    def cases(t, flag):
        answer = set()
        for k, row in records.items():
            run = row["runs"][t]
            require(type(run["passed"]) is type(run["delivered"]) is bool
                    and (not run["passed"] or (run["delivered"] and not run["fault"]
                                                and run["final_hold"] >= 100)),
                    "invalid physical delivery or hold")
            if run[flag]:
                answer.add(k)
        return answer

    metrics = {}
    reference = tags[0]
    for t in (*prior, *tags):
        passed, delivered, faults = (cases(t, flag) for flag in ("passed", "delivered", "fault"))
        lost = cases(reference, "passed") - passed
        missed = cases(reference, "delivered") - delivered
        new_faults = faults - cases(reference, "fault")
        metrics[t] = dict(passed=len(passed), delivered=len(delivered), faults=sorted(faults),
                          lost=sorted(lost), new_faults=sorted(new_faults), missed=sorted(missed),
                          recovered=sorted(passed-cases(reference, "passed")),
                          prior_losses={p: sorted(cases(p, "passed")-passed) for p in prior})

    def rank(tag):
        r = metrics[tag]
        return len(r["faults"]), -r["passed"], -r["delivered"], tags.index(tag)

    # A tie keeps the simpler controller. Do not promote a loss of earlier
    # successful support to the role of an apparent learning improvement.
    def allowed(tag):
        r = metrics[tag]
        return not (r["lost"] or r["new_faults"] or r["missed"] or any(r["prior_losses"].values()))

    chosen = min(filter(allowed, tags), key=rank, default=None)
    return dict(field=field, candidate=chosen, reference=reference, metrics=metrics,
                analysis_only=True, public_only=True, training=False, promote=False)
