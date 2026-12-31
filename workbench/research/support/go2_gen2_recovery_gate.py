"""Section 7: permit one training-only repair at the second subdivision."""
from ..analysis.go2_gen2_mass_step import assess, SEEDS


def static_recovery(history, weights):
    stages = (("credit42", .25), ("half48", .125), ("half49", .0625))
    if len(history) != len(stages) or set(weights) != {
        role + seed for role in ("nom", "dr") for seed in SEEDS
    }:
        raise ValueError("expected the complete two-seed subdivision history")
    reports = []
    for pair, (name, mass) in zip(history, stages, strict=True):
        report = assess(pair, name, mass)
        if pair["tip"]["weights"] != weights or any(s["lost"] for s in report["seeds"].values()):
            raise ValueError("changed parent or learned regression")
        if name != "half49" and not report["subdivide"]:
            raise ValueError("unsupported subdivision")
        reports.append(report)
    last = reports[-1]
    # Section 6: a single failing seed starts the same comparison on both.
    # Sharing is with that seed's OFF and D2, never across training seeds.
    shared = {scene for s in last["seeds"].values() if not s["clear"] for scene in s["shared"]}
    if last["revisit_original"] or not shared:
        raise ValueError("no common terminal failure for static recovery")
    return dict(training_only=True, promote=False, depth=2, shared=sorted(shared),
                reports=reports, repeat_before_original=["half49tip", "half49matched"])
