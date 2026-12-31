"""Registered training clocks. The extra nominal tail cannot rescue a late stop."""
from pathlib import Path
import re

import numpy as np

if __package__:
    from ..support.go2_gen2_criteria import criteria
    from .go2_robust_reward import reward
else:
    from go2_gen2_criteria import criteria
    from go2_robust_reward import reward


def contract(c):
    if "gen2_impacts" in c:
        raise ValueError("unregistered impact in paired credit clock")
    rules = criteria(c)
    if c.get("credit_version") == 4 or "gen2_stage_four" in c:
        return impact_control(c, rules)
    if c.get("credit_version") == 3 or "gen2_surface" in c or "gen2_stage_three" in c:
        if __package__:
            from .go2_gen2_surface_credit import surface_clock
        else:
            from go2_gen2_surface_credit import surface_clock
        return surface_clock(c, rules)
    if c.get("stratum") in ("load_arm","arm_switch","load"):
        return moving_load_clock(c, rules)
    if c.get("train_budget")==15360 or c.get("stratum")=="edge":
        return practice_clock(c,rules)
    arm_pair = c.get("stratum") == "arm"
    random_arm = arm_pair and c["branch"].startswith("dr")
    if (c.get("credit_version") != 2 or c.get("credit_mode") != "same_tick"
            or c.get("split") != "train" or c.get("path") != "D2"
            or c.get("robust",{}).get("mode") != "gen2"
            or c.get("stratum") not in ("arm","retain","failure","switch")
            or any(k in c for k in ("events","push","physical","mu","terrain","gen2_carry","ablate"))
            or c["tail"] != (300 if arm_pair else 220)
            or bool(c.get("dynamic")) != random_arm
            or (rules.name=="random") != random_arm
            or (random_arm and c.get("gen2_dynamic_support")!="carriage")
            or (not random_arm and c.get("gen2_walk_support")!="gravity")):
        raise ValueError("unregistered paired credit clock")
    return rules


def practice_clock(c,rules):
    kind=c.get("stratum")
    label=c.get("branch","")
    parent=c.get("train_parent",{})
    spec=c.get("robust",{})
    if (kind not in ("edge","retain") or c.get("train_budget")!=15360
            or parent.get("updates")!=(7 if kind=="retain" else 8)
            or label[-6:] not in ("226101","226102") or label[:-6] not in ("dr","nom")
            or parent.get("branch")!=label or c.get("parent_source")!=label
            or c.get("train_block")!=0 or c.get("split")!="train" or c.get("path")!="D2"
            or type(c.get("n")) is not int or not 364<=c["n"]<=476 or c.get("tail")!=220 or rules.name!="flat"
            or c.get("credit_version")!=2 or c.get("credit_mode")!="same_tick"
            or c.get("gen2_terminal")!="angular135" or c.get("arm_diagnostics") is not True
            or c.get("gen2_walk_support")!="gravity" or not c.get("gen2_ideal")
            or spec.get("mode")!="gen2" or spec.get("sigma")!=.12
            or spec.get("sign") not in (-1,1) or type(spec.get("noise")) is not int
            or any(k in c for k in ("events","push","physical","mu","terrain","ablate","dynamic",
                                     "gen2_carry","gen2_probe","gen2_dynamic_support","cmd","gen2_restart"))
            or ("switch" in c)!=(kind=="edge")):
        raise ValueError("unregistered practice")
    if kind=="edge":
        (tick,cmd),=c["switch"]
        if (type(tick) is not int or not 150<=tick<=270 or np.shape(cmd)!=(3,)
                or not np.isfinite(cmd).all() or not np.any(cmd)):
            raise ValueError("invalid practice switch")
    return rules


def moving_load_clock(c, rules):
    """A single 8-direction, paired-sign update within the stage-two budget."""
    label = c.get("branch","")
    seed = label[-6:]
    loaded = label == "dr"+seed
    spec = c.get("robust",{})
    parent = c.get("train_parent",{})
    switching = c.get("stratum")=="arm_switch"
    static = c.get("stratum")=="load"
    if static and parent.get("updates")!=6:
        raise ValueError("missing static load parent")
    if switching:
        events=c.get("switch",[])
        last=0
        if not (1<=len(events)<=2 and parent.get("updates")==5):
            raise ValueError("missing paired switch")
        for tick,cmd in events:
            if (type(tick) is not int or not last<tick<c["n"] or np.shape(cmd)!=(3,)
                    or not np.isfinite(cmd).all() or not np.any(cmd)):
                raise ValueError("invalid moving switch")
            last=tick
        if loaded and ("gen2_probe" not in c or not c.get("gen2_first")):
            raise ValueError("missing arm switch probe")
    if (seed not in ("226101","226102") or label not in ("nom"+seed,"dr"+seed)
            or c.get("split")!="train" or c.get("path")!="D2"
            or c.get("credit_version")!=2 or c.get("credit_mode")!="same_tick"
            or c.get("train_block")!=0 or c.get("train_budget")!=11520
            or type(c.get("n")) is not int or not 364<=c["n"]<=476 or c.get("tail")!=300
            or c.get("gen2_terminal")!="angular135" or c.get("arm_diagnostics") is not True
            or spec.get("mode")!="gen2" or spec.get("sigma")!=.12
            or spec.get("sign") not in (-1,1) or type(spec.get("noise")) is not int
            or parent.get("branch")!=label or type(parent.get("updates")) is not int
            or parent["updates"]<3
            or c.get("parent_source")!=("dr"+seed if parent["updates"]==3 else label)
            or any(k in c for k in ("events","push","physical","mu","terrain","ablate",
                                     "gen2_screen","suite","cmd","gen2_restart"))
            or ("switch" in c)!=switching or ("gen2_carry" in c)!=(loaded and not switching) or (rules.name=="random")!=loaded
            or bool(c.get("dynamic"))!=(loaded and not static)
            or (loaded and ((not switching and c["gen2_carry"]["expected"]["mode"] not in ("G","H"))
                            or (not static and c.get("gen2_dynamic_support")!="carriage")))
            or ((not loaded or static) and (not c.get("gen2_ideal") or c.get("gen2_walk_support")!="gravity"
                                or "gen2_probe" in c or "gen2_dynamic_support" in c))):
        raise ValueError("unregistered moving load clock")
    return rules


def impact_control(c, rules):
    """Validate the same release, parent and exploration budget on both branches."""
    if __package__:
        from .go2_gen2_impact_credit import GROUPS, FIRST_PARENT
    else:
        from go2_gen2_impact_credit import GROUPS, FIRST_PARENT
    group = c.get("stratum")
    branch = c.get("branch", "")
    if group not in GROUPS or branch not in ("nom226101", "nom226102", "dr226101", "dr226102"):
        raise ValueError("unknown impact control")
    spec = c.get("robust", {})
    index = GROUPS.index(group)
    parent = c.get("train_parent", {})
    version = FIRST_PARENT + index
    slot = c.get("pair_index")
    count = 8 if index < 4 else 10
    keys = ("W", "S", "A", "D", "Q", "E", "WA", "WD", "SA", "SD") if group == "retain" else (
        "WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
    forced = branch.startswith("dr") and group != "retain"
    if (("gen2_impacts" in c) != forced or rules.name != ("random" if forced else "flat")
            or c.get("credit_version") != 4 or c.get("credit_mode") != "same_tick"
            or c.get("path") != "D2" or c.get("split") != "train" or c.get("train_block") != 0
            or c.get("train_budget") != (11520 if count == 8 else 15360)
            or c.get("key") not in keys or type(c.get("n")) is not int
            or not 350 <= c["n"] <= 533 or c.get("tail") != 300
            or c.get("pose", "home") != "home" or c.get("settle", 180) != 180
            or any(c.get(k) is not True for k in ("gen2_stage_four", "gen2_stage_two",
                    "arm_diagnostics", "gen2_diagonal_catch"))
            or c.get("gen2_terminal") != "angular135" or not c.get("event_stop")
            or set(parent) != {"branch", "updates", "sha256"}
            or not re.fullmatch("[0-9a-f]{64}", parent["sha256"])
            or parent.get("branch") != branch or parent.get("updates") != version
            or c.get("parent_source") != (branch if index else "dr"+branch[-6:])
            or type(slot) is not int or not 0 <= slot < count+4
            or spec.get("mode") != "gen2" or spec.get("sigma") != .12
            or type(spec.get("sign")) is not int or spec["sign"] not in (-1, 1)
            or spec.get("noise") != int(branch[-6:])*10000 + 100*version + slot
            or any(k in c for k in ("gen2_stage_three", "gen2_carry", "mu", "physical", "terrain",
                    "push", "events", "cmd", "switch", "ablate", "correction", "gen2_restart",
                    "suite", "gen2_screen", "analysis_only", "promote"))):
        raise ValueError("invalid impact branch")
    if set(spec) != {"mode", "noise", "sign", "sigma"}:
        if (set(spec) != {"mode", "noise", "sign", "sigma", "path", "sha256"}
                or spec["sha256"] != parent["sha256"] or Path(spec["path"]).name != "parent.npz"):
            raise ValueError("invalid impact checkpoint")
    if forced and group == "edge":
        floor = c.get("gen2_surface")
        if (not isinstance(floor, dict) or set(floor) != {"normal","offset_m","before","after"}
                or floor["normal"] != [0.,1.] or floor["offset_m"] != 0.
                or not all(type(floor[k]) is float and np.isfinite(floor[k]) for k in ("before","after"))
                or not .50 <= min(floor["before"], floor["after"]) < .65
                or not .95 < max(floor["before"], floor["after"]) <= 1.05):
            raise ValueError("missing or invalid split floor")
    elif "gen2_surface" in c:
        raise ValueError("unexpected material on impact control")
    if forced and group == "arm":
        if (not c.get("dynamic") or not c.get("gen2_first") or not c.get("release_arm_servo")
                or c.get("domain") != "gen2-arm" or c.get("gen2_dynamic_support") != "carriage"
                or "gen2_probe" not in c or "gen2_walk_support" in c or "gen2_ideal" in c
                or c.get("arm_certificate", {}).get("accepted") is not True):
            raise ValueError("missing moving impact support")
    elif (c.get("gen2_walk_support") != "gravity" or c.get("gen2_ideal") is not True
          or any(k in c for k in ("gen2_probe", "gen2_dynamic_support", "domain", "dynamic",
                                  "release_arm_servo", "arm_certificate", "gen2_first"))):
        raise ValueError("invalid static impact support")
    return rules


def verify_impact_update(trials):
    """Check all signed pairs, including unused reserves, before starting physics."""
    if __package__:
        from .go2_gen2_impact_credit import ImpactCredit, verify_arm_window
    else:
        from go2_gen2_impact_credit import ImpactCredit, verify_arm_window
    first = trials[0]
    for c in trials:
        impact_control(c, criteria(c))
        if "gen2_impacts" in c:
            clock = ImpactCredit.planned(c)
            if c["stratum"] == "arm":
                verify_arm_window(c, clock)
        if any(c[k] != first[k] for k in ("stratum", "train_parent", "branch", "train_budget")):
            raise ValueError("mixed impact updates")
    count = 8 if first["train_budget"] == 11520 else 10
    if (len(trials) != 2*(count+4)
            or sum(c["n"]+c["tail"] for c in trials[:2*count]) != first["train_budget"]):
        raise ValueError("wrong impact budget")
    def physical(c):
        return {k:v for k,v in c.items() if k not in ("name", "robust", "pair_index")}
    if len({c["scene"] for c in trials[:2*count:2]}) != count:
        raise ValueError("duplicate primary scene")
    for i, (a,b) in enumerate(zip(trials[::2], trials[1::2], strict=True)):
        if (a["pair_index"] != i or b["pair_index"] != i
                or a["robust"]["sign"] != 1 or b["robust"] != dict(a["robust"], sign=-1)
                or physical(a) != physical(b)):
            raise ValueError("mismatched signed impact pair")
        if i >= count and physical(a) != physical(trials[2*(i-count)]):
            raise ValueError("changed impact reserve")


def training_reward(c, rows, knee, targets, phases, fault, truncated):
    rules = contract(c)
    horizon = c["n"]+c["tail"]
    scored = c["n"]+rules.tail
    steps = len(targets)
    if (not 0 < steps <= horizon or len(rows)!=steps+1 or len(phases)!=steps
            or knee.shape!=(steps+1,4) or targets.shape!=(steps,50)
            or truncated != (not fault and steps<horizon)
            or not np.array_equal(rows[:,0],np.arange(steps+1))
            or not all(np.isfinite(a).all() for a in (rows,knee,targets))):
        raise ValueError("invalid paired credit horizon")
    length = min(steps,scored)
    window = None
    if c["credit_version"] in (3, 4):
        if __package__:
            from .go2_gen2_tracking_credit import Tracking
        else:
            from go2_gen2_tracking_credit import Tracking
        window = Tracking.for_case(c)
    rt = reward(rows[:length+1], knee[:length+1], targets[:length], horizon=scored,
                fault=bool(fault and steps<=scored), truncated=bool(truncated and steps<scored),
                placement_phases=phases[:length], rules=rules, window_credit=window)
    if steps <= scored:
        if fault:
            rt[-1] -= .06*(horizon-scored)
        return rt
    if np.any(rows[scored:-1,56:59]):
        raise ValueError("command after nominal release")
    extra = rows[scored+1:]
    guard = np.zeros(steps-scored)
    invalid = ((extra[:,9]!=1) | np.any(extra[:,7:9],axis=1)
               | (abs(extra[:,4:6]).max(1)>rules.tilt))
    if invalid.any():
        guard[np.argmax(invalid)] -= 18.
    if fault:
        guard[-1] -= 35. + .06*(horizon-steps)
    return np.r_[rt,guard]
