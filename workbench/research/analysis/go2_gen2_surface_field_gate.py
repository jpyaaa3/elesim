"""Judge one registered stage-three split from independently replayed roles.

The caller binds the plans, nine actor roles, physical bundle and raw files,
checks A before opening B, and pairs both splits. Neither a prefix nor a full
motion pass replaces the separate prior-success retention experiment.
"""
from collections import Counter
from math import isfinite

from .go2_gen2_credit import stats
from .go2_gen2_panels import (
    COMMANDS, STRATA, TOTAL_MIN, Measurement, Panel, motion,
)
from .go2_gen2_stage_two_admission import LABELS, SEEDS, Observation
from .go2_gen2_stage_two_review import METRICS, _counts, _witness
from .go2_gen2_surface import FEET
from .go2_gen2_surface_screen import _verify
from .go2_robust_acceptance_registry import SHA256, digest, require
from ..experiments.go2_gen2_surface_field_roles import _source
from ..support.go2_gen2_criteria import RANDOM, criteria
from ..support.go2_gen2_stage_two_development import scene_id
from ..support.go2_gen2_surface_transport import LOADS, STRATUM

SIZE = len(STRATA[3])*32
WIDTH = len(COMMANDS)


def _exposure(case, index, row):
    """Use the field G sweep and certified H rail under their own readbacks."""
    evidence = row["transport"]
    g = evidence["ground"]
    boundary = g["surface"]["before"] != g["surface"]["after"]
    require(g["boundary"] is boundary and set(g["feet"]) == set(FEET)
            and g["reached"] is (all(g["feet"][k]["active_loaded_ticks"] > 0 for k in FEET)
                                 and (not boundary or bool(g["transitioned_feet"]))),
            "inconsistent loaded material exposure")
    delivered = g["complete"] and g["reached"]
    if case["stratum"] == STRATUM:
        mode, mass = LOADS[index]
        target = case["gen2_carry"]["expected"]
        require(evidence["mode"] == target["mode"] == mode
                and target["payload"]["mass_kg"] == mass and abs(evidence["load_kg"]-mass) < 1.e-7
                and evidence["plant_sha256"] == target["model_sha256"]
                and type(evidence["held_bounded"]) is bool, "wrong carried assembly")
        delivered = delivered and evidence["held_bounded"]
        if evidence["held_bounded"]:
            require(evidence["arm"]["readback_confirmed"] and evidence["geometry"]["bounded"]
                    and evidence["rates"]["complete"] and 0 <= evidence["rail_error_mm"] <= 1.,
                    "unverified arm readback")
            if mode == "G":
                require(evidence["contacts"] == 0 and set(evidence["axes"]) == set("0123")
                        and all(a["reached"] is True for a in evidence["axes"].values()),
                        "incomplete four-axis motion")
            else:
                aim = case["gen2_carry"]["certificate"]["rail"]["span_mm"]
                require(abs(evidence["span_mm"]-aim) <= 2., "different rail travel")
    else:
        require(evidence["support"]["readback_confirmed"] is True
                and (evidence["reverse"] is not None) == ("switch" in case),
                "unverified static support or reversal")
    require(row["reached"] is delivered, "inconsistent surface delivery")


def _validate(split, observations):
    scenes, raw = set(), set()
    for i, o in enumerate(observations):
        c = o.case
        kind, index = STRATA[3][i//32], i//WIDTH % 4
        _source(c, f"dev3{split}{kind}{index}", COMMANDS[i % WIDTH])
        require(c["seed"] == observations[0].case["seed"] and c["gen2_stage_three"] is True
                and criteria(c) == RANDOM and c["tail"] == RANDOM.tail
                and bool(c.get("dynamic")) == (kind == STRATUM)
                and bool(c.get("switch")) == (kind == "friction_reverse")
                and c["scene"] == scene_id(c) and c["scene"] not in scenes,
                "wrong or repeated physical field scene")
        scenes.add(c["scene"])
        require(set(o.scores) == set(o.stand) == LABELS, "missing paired evidence")
        for role, row in o.scores.items():
            require(SHA256.fullmatch(row["sha256"]) and row["sha256"] not in raw,
                    "reused physics or missing digest")
            raw.add(row["sha256"])
            require(row["criteria_version"] == 2 and row["profile"] == RANDOM.name
                    and row["independent"] is row["solver_free"] is True
                    and all(isfinite(row[k]) and row[k] >= 0 for k in ("roll", "pitch"))
                    and row["execution"] == ("aborted" if row["fault"] else "finished")
                    and (row["status"] == "PASS") == (not row["violations"])
                    and type(row["passed"]) is type(row["reached"]) is bool,
                    "inconsistent field motion score")
            _verify(row, o.scores["base"], c, role)
            _exposure(c, index, row)
            mask = o.stand[role]
            # A guard trip can truncate the stop, or even precede release.
            # Count that trial as a physical failure without padding its tail.
            require(len(mask) == max(0, row["ticks"]-c["n"]) <= RANDOM.tail
                    and all(type(v) is bool for v in mask)
                    and (row["fault"] or len(mask) == RANDOM.tail), "missing Stand observations")
            if len(mask) == RANDOM.tail:
                stop, _ = RANDOM.stand(mask)
                require(all(row[k] == stop[k] for k in ("stable_tick", "final_hold")),
                        "different Stand timeline")
            if row["passed"]:
                require(all(isfinite(row[k]) for k in METRICS), "missing paired measurement")


def _action(n, unsafe, lost, failed, directions, strata, witnessed):
    # Even an early prefix must be judged against the full registered count.
    if unsafe or lost:
        return "rollback"
    if max(directions.values(), default=0) >= 2 or 10*(SIZE-len(failed)) < 9*SIZE:
        return "half_step"
    if (SIZE-len(failed) < TOTAL_MIN[3] or max(strata.values(), default=0) > 1
            or (n == SIZE and not witnessed)):
        return "hold"
    return "motion_pass" if n == SIZE else "continue"


def _seed(split, observations, bundle, seed):
    tag, off = "dr"+str(seed), "off"+str(seed)
    controls = ("base", off, "prev"+str(seed), "nom"+str(seed))
    groups = {r: {} for r in (tag, *controls)}
    entries, measurements, witnesses = [], [], []
    unsafe, lost, failed = [], [], []
    directions, strata = Counter(), Counter()
    for o in observations:
        c, x = o.case, o.scores[tag]
        scene, name = c["scene"], c["name"]
        for role in groups:
            groups[role][scene] = o.scores[role]
        entries.append((c, x))
        complete = x["execution"] == "finished" and x["ticks"] == c["n"] + RANDOM.tail
        peak = max(x["roll"], x["pitch"])
        safe = (complete and x["reached"] and RANDOM.safe(o.stand[tag], peak)
                and all(reason in ("tracking", "yaw_leak") for _, reason in x["violations"]))
        if not safe:
            unsafe.append(name)
        # Nominal is an experimental contrast, never the prior accepted actor.
        prior = any(o.scores[r]["passed"] for r in controls[:3])
        if not x["passed"]:
            failed.append(dict(name=name, tick=x["first_violation"],
                               reason=x["reason"] or "missing exposure"))
            directions[c["key"]] += 1
            strata[c["stratum"]] += 1
            if prior:
                lost.append(name)
        if _witness(x, o.scores[off]):
            witnesses.append(name)
        measurements.append(Measurement(scene, c["key"], c["stratum"], x["sha256"], complete,
                                        x["reached"], peak, 0, int(not safe), o.stand[tag],
                                        x["passed"], prior, RANDOM.name))
    n = len(observations)
    action = _action(n, unsafe, lost, failed, directions, strata, witnesses)
    panel = Panel(seed, split, digest([bundle, tag]), tuple(measurements))
    if action == "motion_pass":
        motion(3, panel)
    report = dict(passed=n-len(failed), failed=failed, unsafe=unsafe, lost=lost,
                  failed_by_direction=directions, failed_by_stratum=strata,
                  direction=_counts(entries, "key", COMMANDS),
                  stratum=_counts(entries, "stratum", STRATA[3]),
                  responded=len(witnesses), physical_response=witnesses,
                  reject=action not in ("continue", "motion_pass"), action=action,
                  comparisons={r: stats(groups[tag], groups[r]) for r in controls})
    return report, panel


def summarize(split, observations: list[Observation], bundle):
    """Return a stage-two-compatible report and two unpromoted motion panels."""
    n = len(observations)
    require(split in ("A", "B") and n <= SIZE and n % WIDTH == 0
            and (not n or SHA256.fullmatch(bundle)), "wrong split, bundle or short batch")
    _validate(split, observations)
    seeds, panels = {}, []
    for seed in SEEDS:
        seeds[str(seed)], panel = _seed(split, observations, bundle, seed)
        panels.append(panel)
    return dict(executed=n, missing=SIZE-n, seeds=seeds, promote=False,
                stop=any(s["reject"] for s in seeds.values())), panels
