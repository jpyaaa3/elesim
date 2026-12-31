"""Section 7 diagnostic. Only paired failure on a new mass opens a half step."""
from math import isfinite
from .go2_gen2_public_record import ROLES
from ..experiments.go2_robust_factor_design import COMMANDS

SEEDS = ("226101", "226102")


def _panel(data, tag, mass):
    if data["trial"] != tag or data["promote"] is not False or not data["public_only"]:
        raise ValueError("expected a public carry comparison")
    key = "matched" if tag.endswith("matched") else "tip"
    if set(data["records"]) != {key}:
        raise ValueError("different mass location")
    roles = data["records"][key]
    expected = {key+"-d2-"+d+"-385" for d in COMMANDS}
    if set(roles)!=ROLES or any(set(group)!=expected for group in roles.values()):
        raise ValueError("incomplete seven-role panel")
    for scene in sorted(expected):
        for field in ("initial_hash","command_hash","environment_hash"):
            hashes={group[scene][field] for group in roles.values()}
            if len(hashes)!=1 or not all(hashes):
                raise ValueError("different starting state, command or environment")
        for group in roles.values():
            x=group[scene]
            load=x["transport"]
            if (x["criteria_version"]!=2 or x["profile"]!="random" or not x["solver_free"]
                    or not x["independent"] or abs(load["load_kg"]-mass)>1.e-7
                    or not isfinite(load["load_kg"]) or load["mode"]!=("G" if key=="tip" else "H")
                    or "trim" not in load or x["release"]!=385):
                raise ValueError("different load, controller or scoring clock")
            reasons={reason for _,reason in x["violations"]}
            if "preparation" in reasons:
                raise ValueError("initial Stand must be fixed before mass subdivision")
            if x["fault"] and (x["fault"] not in reasons or x["execution"]!="aborted" or not 0<x["ticks"]<=685):
                raise ValueError("unverified protection stop")
            if not x["fault"] and not (x["execution"]=="finished" and x["ticks"]==685
                                       and x["reached"] and load["bounded"]):
                raise ValueError("unverified exposure")
            if x["passed"] != (not reasons and not x["fault"] and x["reached"]):
                raise ValueError("inconsistent motion verdict")
        yield scene,{role:rows[scene] for role,rows in roles.items()}


def assess(panels, prefix, mass):
    if (mass,prefix) not in ((.25,"credit42"),(.125,"half48"),(.0625,"half49")):
        raise ValueError("unsupported mass step")
    if set(panels)!={"tip","matched"} or panels["tip"]["weights"]!=panels["matched"]["weights"]:
        raise ValueError("different actor sets")
    result={}
    for seed in SEEDS:
        shared,lost,unsafe,failed=[],[],[],[]
        for key in ("tip","matched"):
            for name,rows in _panel(panels[key],prefix+key,mass):
                x=rows["dr"+seed]
                if not x["passed"]:
                    failed.append(name)
                    if rows["base"]["passed"] or rows["off"+seed]["passed"]:
                        lost.append(name)
                    else:
                        shared.append(name)
                if x["fault"] or x["final_hold"]<100 or any(
                        r!="tracking" for _,r in x["violations"]):
                    unsafe.append(name)
        result[seed]=dict(shared=shared,lost=lost,unsafe=unsafe,failed=failed,
                          passed=16-len(failed),clear=not unsafe and not lost and len(failed)<=1)
    return dict(diagnostic_only=True,promote=False,kg=mass,seeds=result,
                revisit_original=mass<.25 and all(v["clear"] for v in result.values()),
                subdivide=mass>.0625 and any(v["shared"] and not v["clear"] for v in result.values()))


def training_step(history, moving):
    """Verify the whole public subdivision chain. Never grant stage promotion."""
    stages = (("credit42", .25), ("half48", .125), ("half49", .0625))
    depth = len(history) - 1
    if depth not in (1, 2):
        raise ValueError("missing parent or excess subdivisions")
    weights = moving["weights"]
    if set(weights) != {tag + seed for tag in ("dr", "nom") for seed in SEEDS}:
        raise ValueError("incomplete parent actors")
    for i, panels in enumerate(history):
        verdict = assess(panels, *stages[i])
        if panels["tip"]["weights"] != weights:
            raise ValueError("different actors across levels")
        if i < depth and not verdict["subdivide"]:
            raise ValueError("parent did not justify subdivision")
    if not verdict["revisit_original"]:
        raise ValueError("static pair not cleared")
    name = moving["trial"]
    masses = {"moving46bcylinder": .5, "rail57d"+str(depth): .5 / 2**depth}
    if (name not in masses or moving["promote"] is not False or moving["public_only"] is not True
            or len(moving["records"]) != 1):
        raise ValueError("wrong moving panel")
    group = next(iter(moving["records"].values()))
    expected = {"rail65-cylinder-"+d for d in COMMANDS}
    if set(group) != ROLES or any(set(rows) != expected for rows in group.values()):
        raise ValueError("incomplete rail exposure")
    for key in expected:
        for field in ("initial_hash", "command_hash", "environment_hash"):
            values = {rows[key][field] for rows in group.values()}
            if len(values) != 1 or not all(values):
                raise ValueError("unmatched moving scenes")
        for tag, rows in group.items():
            x = rows[key]
            load = x["transport"]
            if not (x["execution"] == "finished" and not x["fault"] and x["reached"]
                    and x["criteria_version"] == 2 and x["profile"] == "random"
                    and x["solver_free"] and x["independent"] and load["bounded"]
                    and load["mode"] == "H" and abs(load["load_kg"] - masses[name]) <= 1e-7
                    and abs(load["span_mm"] - 65) <= 2 and 0 <= load["rail_error_mm"] <= 1
                    and load["arm"]["readback_confirmed"] and load["rates"]["complete"]):
                raise ValueError("missing moving load evidence")
            if not tag.startswith("nom") and not (
                    x["passed"] and not x["violations"] and x["final_hold"] >= 100):
                raise ValueError("moving transport regression")
    return dict(depth=depth, training_only=True, promote=False, static=verdict,
                moving_kg=masses[name], repeat_original=True)
