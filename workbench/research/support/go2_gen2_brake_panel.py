"""Public v9/v10 brake comparison inputs. No roles, training or seal admission."""
from hashlib import sha256
import json
from pathlib import Path

from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_robust_factor_design import COMMANDS
from .go2_gen2_carry_plan import rail_panels
from .go2_gen2_stage_two_development import scene_id


_PUBLIC = (
    "8171db56ac783da943993eeb3903b94da29397c7a9e72b64e1133c5a0bb28088",
    "096e0e4310b16e6df206c2e3891c79519b37e4b8fd82027a2ea50dd86e612c05",
)
_PRIOR = "1baf3711cd19295afaf9c4a8c132a25d58f0c29ab4ee041fcc22a093e1e0caf5"
_TRAIN = {
    "nom226101": "a0449a21f49bc0abd2c89638524b6b5df497651150d2c25fffd773c2c0a84369",
    "dr226101": "d0d0a2193b827a348df215ead53d18afbaf367c508f5fe22acaa39129e71fa5e",
    "nom226102": "801bc665cb8999b8c9dd959b1df349b577e271dcfdbb85b06040e7554744745c",
    "dr226102": "53e46a7d2f45985e95c78d0289cc4328b96fc7462529750faebfb9d8438d9c51",
}

# Original shard, fresh release tick, rail millimetres and one-way ticks.
# Keep WQ-0, WE-1 and the failed SQ-1 and DQ-0. Balance the two old shards.
_CASES = {
    "WQ": (0, 425, 57, 207), "WE": (1, 441, 65, 212),
    "SQ": (1, 475, 37, 196), "SE": (0, 462, 49, 221),
    "AQ": (1, 493, 19, 112), "AE": (0, 484, 24, 137),
    "DQ": (0, 468, 44, 203), "DE": (1, 476, 30, 174),
}


def _read(path, pin):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing direct input " + path.name)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("changed brake input " + path.name)
    return json.loads(raw)


def _inputs(root):
    old = [_read(root/"v2-upper615"/f"public{i}.json", pin) for i, pin in enumerate(_PUBLIC)]
    folder = root/"v2-drill778"
    prior = set(_read(folder/"excluded.json", _PRIOR))
    training = set()
    sweeps = set()
    for tag, pin in _TRAIN.items():
        for case in _read(folder/(tag+".json"), pin):
            if case["scene"] != scene_id(case) or case["branch"] != tag:
                raise ValueError("changed training identity")
            training.add(case["scene"])
            if case.get("dynamic"):
                sweeps.add(case["gen2_probe"]["target_sha256"])
    existing = {scene_id(c) for group in old for c in group}
    if (len(prior) != 1496 or len(training) != 32 or len(existing) != 16
            or not existing <= prior or training & prior or len(sweeps) != 16):
        raise ValueError("incomplete or overlapping brake history")
    for group in old:
        if tuple(c["key"] for c in group) != COMMANDS:
            raise ValueError("wrong public direction order")
        sweeps.update(c["gen2_probe"]["target_sha256"] for c in group)
    return old, prior | training, sweeps


def _fresh(i, key):
    _, n, span, half = _CASES[key]
    groups = rail_panels(span, half, release=n, cylinder_kg=.5)
    row = next(rows[i] for mode, rows in groups if mode == "cylinder")
    row.update(name=f"open-load_arm-{key}-782", split="open", stratum="load_arm")
    row["scene"] = scene_id(row)
    return row


def _compare(old, new, seen, sweeps):
    # The historic arm certificate remains verbatim. A new motion receives
    # the currently checked certificate. common_plant checks XML and inertia.
    variable = {"name", "split", "n", "scene", "gen2_probe", "gen2_carry", "arm_certificate"}
    def fixed(row):
        return {k: v for k, v in row.items() if k not in variable}
    key = old["key"]
    shard, n, span, half = _CASES[key]
    rail = new["gen2_carry"]["certificate"]["rail"]
    sweep = new["gen2_probe"]["target_sha256"]
    if (old["name"] != f"A-load_arm-{key}-{shard}" or old["scene"] != scene_id(old)
            or fixed(new) != fixed(old) or new["arm_certificate"]["accepted"] is not True
            or (new["n"], rail["span_mm"], rail["half_ticks"]) != (n, span, half)):
        raise ValueError("changed original brake command or new motion")
    if new["scene"] != scene_id(new) or new["scene"] in seen or sweep in sweeps:
        raise ValueError("exposed, repeated or invalid brake scene")
    seen.add(new["scene"])
    sweeps.add(sweep)


def build(root):
    """Return eight historical then eight fresh cases in COMMANDS order."""
    old, seen, sweeps = _inputs(Path(root))
    original, fresh = [], []
    for i, key in enumerate(COMMANDS):
        source = old[_CASES[key][0]][i]
        case = _fresh(i, key)
        _compare(source, case, seen, sweeps)
        original.append(source)
        fresh.append(case)
    panel = original + fresh
    plant = common_plant(panel)["expected"]
    if plant["mode"] != "H" or plant["payload"]["mass_kg"] != .5:
        raise ValueError("expected a 500 g held cylinder")
    return panel


def write(root):
    """Publish only the verified physical inputs, never overwrite a panel."""
    payload = json.dumps(build(root), sort_keys=True, allow_nan=False).encode()
    path = Path(root)/"v2-panel782"/"public.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        f.write(payload)
    return sha256(payload).hexdigest()
