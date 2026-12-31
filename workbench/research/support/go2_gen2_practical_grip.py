"""Public G500 calibration from the four audited v10 actors.

This isolated training input has no evaluation role or promotion authority.
The ordinary surface schedule still requires its own parent for the G block.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path


MARKER = "phase790-v10"
BUDGET = 12720
# v2-pair787/status.json, after the signed brake update.
V10 = {
    "dr226101": "869d13bebb8029922a4a81fbd08d0cedcf1e8f3d237946eba020779a3a843114",
    "dr226102": "8c04c40d39db0949c299b011f346579bba47b7909da503226fed0518f79aa408",
    "nom226101": "09064423d5d482b107c4dd594a44d77b94219363407a72f77d213cee28b7a8df",
    "nom226102": "9d84b522556112ad07fdabb8d018d39b3d64cc0a24b1737ece765a49c2941c45",
}
# v2-source838/stage.sha256. The summary binds the paired nominal scene IDs.
INPUTS = {
    "226101-grip.json": "5389af04d93e8819e2254fcc5bce62f06e85237af0fce0a075492455ee1de663",
    "226102-grip.json": "d0654bceada2b24b69e0d8272c7c2449d248f18613e3a1434f784a9cc89ef546",
    "summary.json": "eac014f031f89b71d10030dbab20d925cb28c88e79fffa9775014fdc7f7fe72a",
}


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _pinned(path, pin):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing direct practical grip input " + path.name)
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("changed practical grip input " + path.name)
    return data


def _sources(tag, phase790):
    if not isinstance(tag, str) or tag not in V10:
        raise ValueError("unknown practical grip branch")
    if phase790 is None:
        phase790 = (Path(__file__).resolve().parents[2] / "evidence/generated/go2-gen2-1222g1"
                    / "inc235/bound320/v2-phase790" if __package__ else Path(__file__).with_name("phase790"))
    folder = Path(phase790)
    if folder.is_symlink():
        raise ValueError("indirect phase790 input folder")
    seed = tag[-6:]
    name = seed+"-grip.json"
    rows = json.loads(_pinned(folder/name, INPUTS[name]))
    summary = json.loads(_pinned(folder/"summary.json", INPUTS["summary.json"]))
    group = summary["groups"][seed]
    if (len(rows) != 8 or summary["inputs"][name]["sha256"] != INPUTS[name]
            or 2*sum(c["n"]+c["tail"] for c in rows) != BUDGET
            or any(c["scene"] != info["scene"] or c["seed"] != int(seed)
                   or c["key"] != info["key"] or c["n"] != info["release"]
                   for c, info in zip(rows, group, strict=True))):
        raise ValueError("different phase790 draw")
    return rows, group


def _signed(tag, sources, slot, sign):
    rows, group = sources
    index = slot % 8  # Four reserves reuse physical inputs, never exploration draws.
    base = deepcopy(rows[index])
    if tag.startswith("nom"):
        for key in ("gen2_carry", "gen2_dynamic_support", "gen2_probe", "domain", "dynamic",
                    "release_arm_servo", "arm_certificate", "gen2_surface", "gen2_first",
                    "gen2_grip_sweep", "gen2_brake_sweep"):
            base.pop(key, None)
        base.update(gen2_ideal=True, gen2_walk_support="gravity", scene=group[index]["nominal_scene"])
    noise = int(tag[-6:])*10000 + 100*10 + slot
    return dict(base, name=f"{tag}-{MARKER}-{slot}-{sign}", gen2_practical_grip=MARKER,
                pair_index=slot, branch=tag, train_block=0, train_budget=BUDGET,
                train_parent=dict(branch=tag, updates=10, sha256=V10[tag]), parent_source=tag,
                credit_version=3, credit_mode="same_tick",
                robust=dict(mode="gen2", sigma=.12, noise=noise, sign=sign))


def _batch(tag, phase790):
    sources = _sources(tag, phase790)
    return [_signed(tag, sources, slot, sign) for slot in range(12) for sign in (1, -1)]


def plans(phase790, parents):
    """Read the actual v10 actor and critic of every branch before signing."""
    if __package__:
        from ..experiments.go2_gen2_actor import read
    else:
        from go2_gen2_actor import read
    if set(parents) != set(V10):
        raise ValueError("missing practical grip parents")
    for tag, pin in V10.items():
        path = Path(parents[tag])
        if path.name != tag+"-v10.npz" or path.is_symlink() or not path.is_file():
            raise ValueError("wrong practical grip parent " + tag)
        if read(path, pin)[2] != 10:
            raise ValueError("wrong practical grip parent version")
    return {tag: _batch(tag, phase790) for tag in V10}


def verify_plans(planned, phase790, parents):
    """Verify all four branches and their on-disk parents before dispatch."""
    expected = plans(phase790, parents)
    if _digest(planned) != _digest(expected):
        raise ValueError("changed practical grip plans")
    return {tag: _digest(rows) for tag, rows in expected.items()}


def verify_batch(rows, *, phase790=None):
    """Check one complete pre-initialize plan, including sign order and reserves."""
    if not isinstance(rows, list) or len(rows) != 24 or not isinstance(rows[0], dict):
        raise ValueError("incomplete practical grip batch")
    pin = _digest(_batch(rows[0].get("branch"), phase790))
    if _digest(rows) != pin:
        raise ValueError("changed practical grip batch")
    return pin


def _checked(case, phase790, replay_parent):
    tag, slot, spec = case.get("branch"), case.get("pair_index"), case.get("robust")
    if (type(slot) is not int or not 0 <= slot < 12 or not isinstance(spec, dict)
            or type(spec.get("sign")) is not int or spec["sign"] not in (1, -1)):
        raise ValueError("invalid practical grip pair")
    sources = _sources(tag, phase790)
    expected = _signed(tag, sources, slot, spec["sign"])
    if "path" in spec:
        if not isinstance(spec["path"], str) or not spec["path"]:
            raise ValueError("missing practical grip checkpoint")
        expected["robust"].update(path=spec["path"], sha256=V10[tag])
        if "training_limit" in case:
            limit = case["training_limit"]
            if type(limit) is not int or not 0 < limit <= expected["n"]+expected["tail"]:
                raise ValueError("invalid practical grip budget cut")
            expected.update(boot=True, training_limit=limit)
    if _digest(case) != _digest(expected):
        raise ValueError("changed practical grip case")
    if "path" in spec:
        # Offline credit replay can supply the archived parent if the original
        # mount no longer exists. Never shadow an existing altered checkpoint.
        path = Path(spec["path"])
        if replay_parent is not None and not path.exists() and not path.is_symlink():
            path = Path(replay_parent)
        _pinned(path, V10[tag])
    return sources[0][slot % 8]


def practical_clock(case, rules, *, phase790=None, replay_parent=None):
    """Validate the training row without changing the registered credit clock."""
    if __package__:
        from .go2_gen2_criteria import criteria
        from ..experiments.go2_gen2_tracking_credit import Tracking
    else:
        from go2_gen2_criteria import criteria
        from go2_gen2_tracking_credit import Tracking
    _checked(case, phase790, replay_parent)
    if rules != criteria(case):
        raise ValueError("different practical grip criteria")
    Tracking.for_case(case)
    return rules


def original(case, *, phase790=None, replay_parent=None):
    """Recover the exact unsigned DR row for phase_path, including its retiming."""
    source = _checked(case, phase790, replay_parent)
    if not case["branch"].startswith("dr"):
        raise ValueError("nominal training has no gripper trajectory")
    return source
