"""Two unsealed halves of the practical loaded brake screen. No stage promotion."""
from .go2_gen2_brake_probe import _score
from .go2_robust_acceptance_registry import SHA256, digest, require
from ..experiments.go2_robust_factor_design import COMMANDS


SEEDS = ("226101", "226102")


def verdict(raw, stop, bounded):
    """Separate lost balance, failed stops, and command misses in one physical run."""
    result = _score(raw, stop)
    # Speed and yaw tracking have a 15/16 floor. Every other safety or
    # ownership issue still blocks an entire candidate on its first occurrence.
    safety = dict(raw, violations=[(t, reason) for t, reason in raw["violations"]
                                   if reason not in ("tracking", "yaw_leak")])
    safety["status"] = "FAIL" if safety["violations"] else "PASS"
    guard = _score(safety, stop)
    return dict(stable=bool(bounded and guard["no_other_failure"]),
                stopped=stop["functional"]["ok"], precise=stop["strict"]["ok"],
                success=bool(bounded and result["functional_pass"]),
                official_motion_pass=bool(bounded and result["strict_pass"]),
                reasons=result["other_reasons"], margin=stop["functional"]["margin"])


def screen(public, records, *, halves, controls=False):
    """Only a complete, paired control rerun can establish no lost successes."""
    require(type(halves) is int and halves in (1, 2) and (not controls or halves == 2),
            "wrong screen phase")
    require(len(public) == 16 and [c["key"] for c in public] == list(COMMANDS)*2
            and len({c["scene"] for c in public}) == len({c["name"] for c in public}) == 16,
            "incomplete or duplicate public panel")
    half = public[:8*halves]
    roles = ("dr", "off", "prev") if controls else ("dr",)
    expected = {f"{role}{seed}-{c['name']}" for c in half for seed in SEEDS for role in roles}
    require(set(records) == expected and len({r["sha256"] for r in records.values()}) == len(records)
            and all(SHA256.fullmatch(r["sha256"]) for r in records.values()), "missing or repeated trial")
    for c in half:
        group = [records[f"{role}{seed}-{c['name']}"] for seed in SEEDS for role in roles]
        for r in group:
            require(r["identity"] == group[0]["identity"] and r["public_sha256"] == digest(c)
                    and len(r["identity"]) == 4 and r["identity"][-1] == c["n"],
                    "unpaired physical inputs")
            require(all(type(r[k]) is bool for k in ("stable", "stopped", "success", "precise"))
                    and (not r["success"] or r["stable"] and r["stopped"]), "invalid stop evidence")
    summary = {}
    for seed in SEEDS:
        def passed(role):
            return {c["name"] for c in half if records[f"{role}{seed}-{c['name']}"]["success"]}

        good = passed("dr")
        lost = {k: sorted(passed(k)-good) for k in roles[1:]}
        recovered = {k: sorted(good-passed(k)) for k in roles[1:]}
        rows = [records[f"dr{seed}-{c['name']}"] for c in half]
        hazard = [c["name"] for c, r in zip(half, rows) if not r["stable"] or not r["stopped"]]
        summary[seed] = dict(passed=len(good), stable=sum(r["stable"] for r in rows),
                             functional_stop=sum(r["stopped"] for r in rows),
                             precise_stop=sum(r["precise"] for r in rows),
                             by_command={key:sum(c["name"] in good for c in half if c["key"] == key)
                                         for key in COMMANDS},
                             unsafe_or_unstopped=hazard, lost=lost, recovered=recovered,
                             reject=bool(hazard or len(half)-len(good) > 1 or any(lost.values())))
    reject = any(s["reject"] for s in summary.values())
    next_step = ("stop" if reject else "second_half" if halves == 1 else
                 "controls" if not controls else "compare_candidates")
    return dict(seeds=summary, per_seed=len(half), unexecuted_per_seed=16-len(half),
                next_step=next_step, practical_pass=bool(controls and not reject),
                controls=controls, promote=False, training=False)
