"""Registered stage-three policy-gradient inputs, also used by the isolated worker."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

if __package__:
    from .go2_gen2_surface import surface
    from .go2_gen2_tracking_credit import Tracking
else:
    from go2_gen2_surface import surface
    from go2_gen2_tracking_credit import Tracking


@dataclass(frozen=True)
class Update:
    name: str
    stratum: str
    pairs: int
    budget: int
    payload: str = ""


# One assembly per update. Repay the 1,920 ticks borrowed from retention
# in the preceding block, without cutting off a commanded stop.
UPDATES = (
    Update("floor", "friction", 8, 10880),
    Update("reverse", "friction_reverse", 8, 9760),
    Update("grip", "friction_load_arm", 8, 12720, "G"),
    Update("wrap", "friction_load_arm", 8, 12720, "H"),
    Update("retain", "retain", 12, 17280),
    Update("edge", "edge", 8, 13440),
)
SEEDS = (226101, 226102)
KEYS = ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
INITIAL = 9


def noise_id(seed, update, index):
    return seed*10000 + 100*update + index


def surface_clock(c, rules):
    """Validate inputs both before boot and after a potential budget cut."""
    parent = c.get("train_parent", {})
    version = parent.get("updates")
    if type(version) is not int or not INITIAL <= version < INITIAL+len(UPDATES):
        raise ValueError("unknown surface parent")
    group = UPDATES[version-INITIAL]
    branch = c.get("branch", "")
    if branch not in (prefix+str(seed) for seed in SEEDS for prefix in ("nom", "dr")):
        raise ValueError("unknown surface branch")
    seed = int(branch[-6:])
    random = branch.startswith("dr") and group.name != "retain"
    loaded = random and bool(group.payload)
    if ("gen2_grip_sweep" in c or "gen2_brake_sweep" in c) and (
            not loaded or group.payload != "G" or c.get("gen2_grip_sweep") is not True):
        raise ValueError("unexpected four-axis practice")
    switch = group.name in ("reverse", "edge")
    n = c.get("n")
    slot = c.get("pair_index")
    spec = c.get("robust", {})
    source = "dr"+str(seed) if version == INITIAL else branch
    if (set(parent) != {"updates", "sha256", "branch"} or parent["branch"] != branch
            or not re.fullmatch("[0-9a-f]{64}", parent["sha256"])
            or c.get("parent_source") != source or c.get("split") != "train"
            or c.get("path") != "D2" or c.get("stratum") != group.stratum
            or c.get("credit_mode") != "same_tick" or c.get("credit_version") != 3
            or c.get("train_block") != 0 or c.get("train_budget") != group.budget
            or type(slot) is not int or not 0 <= slot < group.pairs+4
            or spec.get("mode") != "gen2" or spec.get("sigma") != .12
            or type(spec.get("sign")) is not int or spec["sign"] not in (-1, 1)
            or spec.get("noise") != noise_id(seed, version, slot)
            or type(n) is not int or c.get("tail") != 300
            or c.get("gen2_terminal") != "angular135" or not c.get("event_stop")
            or any(c.get(k) is not True for k in ("arm_diagnostics", "gen2_stage_two",
                                                 "gen2_stage_three", "gen2_diagonal_catch"))
            or c.get("pose", "home") != "home" or c.get("settle", 180) != 180
            or any(k in c for k in ("cmd", "push", "physical", "mu", "events", "terrain",
                                    "ablate", "gen2_screen", "suite", "gen2_restart", "correction",
                                    "gen2_static", "analysis_only", "promote"))
            or ("switch" in c) != switch or ("gen2_surface" in c) != random
            or ("gen2_carry" in c) != loaded or (rules.name == "random") != random):
        raise ValueError("unregistered surface training")
    if set(spec) != {"mode", "noise", "sign", "sigma"}:
        if (set(spec) != {"mode", "noise", "sign", "sigma", "path", "sha256"}
                or spec["sha256"] != parent["sha256"] or Path(spec["path"]).name != "parent.npz"):
            raise ValueError("invalid surface checkpoint")
    if "training_limit" in c and (type(c["training_limit"]) is not int
                                   or not 0 < c["training_limit"] <= n+300):
        raise ValueError("invalid surface budget cut")
    allowed = KEYS + tuple("WSAD") if group.name == "retain" else KEYS
    if c.get("key") not in allowed:
        raise ValueError("unregistered surface command")
    clock = Tracking.for_case(c)
    if switch:
        (_, first), (tick, second) = clock.commands
        if (not 80 <= tick <= 300 or not 80 <= n-tick <= 300 or
                second not in ((-first[0], -first[1], first[2]), (*first[:2], -first[2]))):
            raise ValueError("invalid surface reversal")
    elif not ((470 <= n <= 517) if group.payload else (350 <= n <= 500)):
        raise ValueError("invalid surface release")
    if random and np.all(surface(c)[2] == .8):
        raise ValueError("unchanged material")
    if loaded:
        if (c["gen2_carry"]["expected"]["mode"] != group.payload
                or c.get("gen2_dynamic_support") != "carriage" or c.get("domain") != "gen2-arm"
                or c.get("dynamic") is not True or c.get("gen2_first") is not True
                or c.get("release_arm_servo") is not True or "gen2_probe" not in c
                or "gen2_walk_support" in c or "gen2_ideal" in c):
            raise ValueError("unregistered moving payload")
    elif (c.get("gen2_walk_support") != "gravity" or c.get("gen2_ideal") is not True
          or any(k in c for k in ("gen2_dynamic_support", "gen2_probe", "dynamic", "domain",
                                  "release_arm_servo", "arm_certificate"))):
        raise ValueError("unregistered static support")
    return rules
