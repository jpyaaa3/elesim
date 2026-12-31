"""Version 5 public paired practice. This contract never opens an evaluation split."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from ..support.go2_gen2_criteria import criteria
    from .go2_gen2_tracking_credit import Tracking
else:
    from go2_gen2_criteria import criteria
    from go2_gen2_tracking_credit import Tracking


@dataclass(frozen=True)
class Update:
    name: str
    stratum: str
    pairs: int
    budget: int
    payload: str = ""


UPDATES = (
    Update("floor", "friction", 8, 10880),
    Update("reverse", "friction_reverse", 8, 9760),
    Update("grip", "friction_load_arm", 8, 12720, "G"),
    Update("wrap", "friction_load_arm", 8, 12720, "H"),
    Update("retain", "retain", 10, 15360),
    Update("edge", "edge", 12, 15360),
)
SEEDS = (226101, 226102)
KEYS = ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
RESERVE = 4
VERSION = "train1"
MASK = "steer-translate-v1"
EDGE = "public977-v1"
V10 = {
    226101: "869d13bebb8029922a4a81fbd08d0cedcf1e8f3d237946eba020779a3a843114",
    226102: "8c04c40d39db0949c299b011f346579bba47b7909da503226fed0518f79aa408",
}
ANCHOR = {
    226101: "43c778e574be85055f3a0ffda87d8b4c80b73078079057ff7bbbd96993f4fa92",
    226102: "63cc3ba275baad7b6b07e7372e994cce5fe6f860cc8c277727728c5fefd38c7e",
}
_FIELDS = ("gen2_deadline", "deadline_source", "deadline_name", "deadline_family",
           "deadline_update", "deadline_epoch", "pair_index", "branch", "train_block",
           "train_budget", "train_parent", "parent_source", "credit_version", "credit_mode",
           "robust", "boot", "training_limit")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _pin(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def noise_id(seed, update, index, epoch):
    # Keep the RNG seed in the uint32 range. New epochs have independent streams.
    raw = f"deadline/{VERSION}/{seed}/{update}/{index}/{epoch}".encode()
    return int.from_bytes(sha256(raw).digest()[:4], "little")


def unsigned(case):
    """Restore the exact registered physical input for the arm-path validators."""
    row = {k: v for k, v in case.items() if k not in _FIELDS}
    row["name"] = case.get("deadline_name")
    if not row["name"] or digest(row) != case.get("deadline_source"):
        raise ValueError("changed deadline physical input")
    return row


def _command(case, update):
    clock = Tracking.for_case(case)
    if update not in (1, 5):
        if "switch" in case:
            raise ValueError("unexpected deadline reversal")
        return None
    if len(clock.commands) != 2:
        raise ValueError("missing deadline reversal")
    (_, first), (tick, second) = clock.commands
    if min(tick, case["n"]-tick) < 80:
        raise ValueError("short deadline reversal")
    if second == (-first[0], -first[1], first[2]):
        return "move"
    if second == (*first[:2], -first[2]):
        return "turn"
    raise ValueError("invalid deadline reversal")


def gripper_donor(row):
    """Reconstitute the exact exposed 500 g sweep, before the WQ to WE turn."""
    if (row.get("gen2_edge") != EDGE or row["key"] != "WQ" or row["n"] != 474
            or row["switch"][0][1] != [.8, 0., -.8]):
        raise ValueError("unexpected edge donor")
    source = dict(row, seed=226102, key="WE", name="train3-carry-G-226102-0-WE",
                  stratum="friction_load_arm",
                  scene="6c841fef01ece7f85b6a33cafc2506790ca852eb13d1ca0d20ba69178c0eb23c")
    del source["switch"], source["gen2_edge"]
    if digest(source) != "339548cb41113c29803aee9264037e3ceafcc8284bb3c1e160f7daa8ea58826a":
        raise ValueError("changed public gripper or floor")
    return source


def contract(case, rules=None):
    """Called for the signed plan and for an individual actual training rollout."""
    u, seed, i, epoch = (case.get(k) for k in ("deadline_update", "seed", "pair_index", "deadline_epoch"))
    if (not all(type(x) is int for x in (u, seed, i, epoch)) or seed not in SEEDS
            or epoch <= 0 or not 0 <= u < len(UPDATES)):
        raise ValueError("unregistered deadline update")
    group = UPDATES[u]
    branch = case.get("branch")
    source = f"dr{seed}" if u == 0 else branch
    parent, actor = case.get("train_parent"), case.get("robust")
    if (branch not in (f"dr{seed}", f"nom{seed}") or case.get("parent_source") != source
            or not isinstance(parent, dict) or set(parent) != {"branch", "updates", "sha256"}
            or parent["branch"] != branch or parent["updates"] != 10+u
            or not _pin(parent["sha256"]) or (u == 0 and parent["sha256"] != V10[seed])
            or not isinstance(actor, dict)):
        raise ValueError("invalid deadline parent")
    fields = {"mode", "deadline", "anchor", "sigma", "sign", "noise"}
    sign = actor.get("sign")
    anchor = np.asarray(actor.get("anchor"), dtype="<f8")
    if (not 0 <= i < group.pairs+RESERVE or actor.get("mode") != "gen2"
            or actor.get("deadline") != MASK or actor.get("sigma") != .12
            or type(sign) is not int or sign not in (-1, 1)
            or actor.get("noise") != noise_id(seed, u, i, epoch)
            or anchor.shape != (30,) or sha256(anchor.tobytes()).hexdigest() != ANCHOR[seed]
            or case.get("name") != f"{branch}-{VERSION}-{epoch}-{u}-{i}-{sign}"):
        raise ValueError("invalid deadline exploration")
    if set(actor) != fields:
        if (set(actor) != fields | {"path", "sha256"} or not isinstance(actor["path"], str)
                or Path(actor["path"]).name != "parent.npz" or actor["sha256"] != parent["sha256"]):
            raise ValueError("different deadline checkpoint")
    if (case.get("gen2_deadline") != VERSION or case.get("credit_version") != 5
            or case.get("credit_mode") != "same_tick" or case.get("train_block") != 0
            or case.get("train_budget") != group.budget or case.get("stratum") != group.stratum
            or case.get("split") != "train" or case.get("path") != "D2" or case.get("tail") != 300
            or case.get("gen2_terminal") != "angular135" or case.get("boot", True) is not True
            or case.get("settle", 180) != 180 or case.get("pose", "home") != "home"
            or case.get("key") not in (KEYS+tuple("WSAD") if u == 4 else KEYS)
            or not case.get("event_stop") or not _pin(case.get("deadline_family"))
            or not _pin(case.get("scene"))
            or not all(case.get(k) is True for k in ("arm_diagnostics", "gen2_stage_two",
                                                    "gen2_stage_three", "gen2_diagonal_catch"))
            or any(k in case for k in ("ablate", "gen2_screen", "suite", "analysis_only",
                                       "promote", "cmd", "push", "physical", "mu", "events",
                                       "correction", "gen2_static", "gen2_restart", "terrain"))):
        raise ValueError("invalid deadline training row")
    original = unsigned(case)
    edge = "gen2_edge" in case
    if edge and (u != 5 or case["gen2_edge"] != EDGE):
        raise ValueError("wrong failure neighbourhood")
    _command(case, u)
    if "training_limit" in case:
        limit = case["training_limit"]
        if (type(limit) is not int or not 0 < limit <= case["n"]+300 or "path" not in actor
                or case.get("boot") is not True):
            raise ValueError("invalid deadline cut")
    varied = branch.startswith("dr") and u != 4
    mode = group.payload
    if edge and i % group.pairs < 4:
        mode = "G"
        if varied:
            gripper_donor(original)
    loaded = varied and bool(mode)
    if (("gen2_surface" in case) != varied or ("gen2_carry" in case) != loaded
            or ("gen2_terrain" in case and not (varied and u == 0))
            or ("gen2_impacts" in case and not (varied and u == 3))):
        raise ValueError("wrong deadline exposure")
    if varied:
        if __package__:
            from .go2_gen2_surface import surface
        else:
            from go2_gen2_surface import surface
        if np.all(surface(case)[2] == .8):
            raise ValueError("unchanged deadline material")
    if "gen2_terrain" in case:
        if __package__:
            from .go2_gen2_mixed_terrain import checked
        else:
            from go2_gen2_mixed_terrain import checked
        checked(case)
    if "gen2_impacts" in case:
        if __package__:
            from .go2_gen2_impact import parse_plan
        else:
            from go2_gen2_impact import parse_plan
        profile = case["gen2_impacts"]
        parse_plan(profile, case["n"]+case["tail"])
        if profile["stage"] != 4 or profile["trace_substeps"] is not True:
            raise ValueError("unregistered training impulse")
    if loaded:
        plant = case["gen2_carry"]["expected"]
        if (plant["mode"] != mode or not 0 < plant["payload"]["mass_kg"] <= (.5 if mode == "G" else 1.)
                or not 470 <= case["n"] <= 517 or case.get("gen2_dynamic_support") != "carriage"
                or case.get("dynamic") is not True or case.get("domain") != "gen2-arm"
                or "gen2_walk_support" in case or "gen2_ideal" in case):
            raise ValueError("invalid deadline moving plant")
    elif (case.get("gen2_walk_support") != "gravity" or case.get("gen2_ideal") is not True
          or any(k in case for k in ("dynamic", "domain", "gen2_probe", "gen2_dynamic_support",
                                     "gen2_grip_sweep", "gen2_brake_sweep", "arm_certificate"))):
        raise ValueError("unexpected deadline arm")
    expected = criteria(case)
    if (rules is not None and rules != expected) or (expected.name == "random") != varied:
        raise ValueError("different deadline scoring rules")
    return expected


def validate_batch(rows):
    """Require one complete update. An early stop may consume only part of its reserve."""
    if not isinstance(rows, (tuple, list)) or not rows:
        raise ValueError("empty deadline batch")
    head = rows[0]
    contract(head)
    update = head["deadline_update"]
    group = UPDATES[update]
    if len(rows) != 2*(group.pairs+RESERVE):
        raise ValueError("incomplete deadline batch")
    common = ("branch", "seed", "train_parent", "deadline_update", "deadline_epoch")
    primary = rows[:2*group.pairs:2]
    terrain = [r["gen2_terrain"]["kind"] for r in primary if "gen2_terrain" in r]
    if (2*sum(r["n"]+300 for r in primary) != group.budget
            or len({r["scene"] for r in primary}) != group.pairs
            or len({r["robust"]["noise"] for r in rows[::2]}) != group.pairs+RESERVE
            or (update < 4 and {r["key"] for r in primary} != set(KEYS))
            or (update == 1 and sum(_command(r, update) == "move" for r in primary) != 4)
            or (terrain and sorted(terrain) != ["climb", "climb", "undulation", "undulation"])
            or sum("gen2_impacts" in r for r in primary) not in (0, 4)
            or (update == 4 and not set("WSAD").issubset(r["key"] for r in primary))):
        raise ValueError("different deadline coverage or budget")
    for i, row in enumerate(rows):
        contract(row)
        if (row.get("gen2_edge") != head.get("gen2_edge")
                or "training_limit" in row or row["pair_index"] != i//2 or row["robust"]["sign"] != (1, -1)[i%2]
                or any(row[k] != head[k] for k in common)
                or row["robust"].get("path") != head["robust"].get("path")
                or row["deadline_source"] != primary[(i//2) % group.pairs]["deadline_source"]
                or row["deadline_family"] != primary[(i//2) % group.pairs]["deadline_family"]):
            raise ValueError("changed deadline pair, reserve or registration")
    return digest(rows)
