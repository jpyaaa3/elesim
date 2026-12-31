"""Frozen phase790 gripper practice, two v10 DR actors, inference only.

The input recipes keep their original train split for path reconstruction.
No training fields, actor noise or additional authority travel with a row.
"""
from copy import deepcopy

if __package__:
    from .go2_gen2_surface_roles import _checkpoint, _digest
else:
    from go2_gen2_surface_roles import _checkpoint, _digest


# v2-screen799/frozen.json, weights only. Parents and nominal actors are excluded.
WEIGHTS = {
    "dr226101": "869d13bebb8029922a4a81fbd08d0cedcf1e8f3d237946eba020779a3a843114",
    "dr226102": "8c04c40d39db0949c299b011f346579bba47b7909da503226fed0518f79aa408",
}

# In file order, 226101-grip.json followed by 226102-grip.json. Bind the
# entire source row, including its XML, surface, release clock and path.
ROWS = {
    (226101, "WE"): "12cefc7f36aec5b0cd64ded4f68e08f5d08b3748d377f586b1b66bba8be13faa",
    (226101, "AQ"): "265eeca2ab9ccdca570d7a86e7457fc065e19ebab8d704cbb86c1bffd9eea0f8",
    (226101, "DQ"): "2178b19c2e95cffe2adb35e8a65d6869ec21a527c3bf04e9968cd7ef3868cf3a",
    (226101, "SE"): "b9ba1b5f68ded294e69ba0f14dff51e305f5eaa63c7bc5299418ab51b04ee80f",
    (226101, "WQ"): "454186e3cdbb743e22eecba1fba5f2376eb797ebc55dd96d3fcf0f4687f1c39d",
    (226101, "AE"): "b41ac4d40525b24dc9e6af6546652702ad4149d05616c948768c8aa4e460b088",
    (226101, "SQ"): "76253720caef307ba281ec351c42f5a875e26ac88708fd395aff4854db90d9e7",
    (226101, "DE"): "5248b76b8f8540f49a7130f65d9ea52a1a44e4e664447ad4f8555055d5aa412a",
    (226102, "WE"): "339548cb41113c29803aee9264037e3ceafcc8284bb3c1e160f7daa8ea58826a",
    (226102, "DQ"): "551f8fe0d4637b997612490231b3fdc297ae5e256b3bcf43cad6b02cef9a9a64",
    (226102, "AQ"): "5520dd6dad75d0ecde732c02275d1a5047ea7203277475f68e39b1f7d3b232ed",
    (226102, "SE"): "5e67a040a755fb1f190cf6543f815841301d51142d59aae4e3854697f8d964b1",
    (226102, "WQ"): "d2c089d62eb603c41a8d64357914d495a066104751b2c8d71215bf32e7f39a50",
    (226102, "SQ"): "9258bf570ba5830d7eb123b80e081c33768116bf00e5d575727e34dc41974e0e",
    (226102, "AE"): "92c8b556a7878560c355b202882f6e91bd8db50ebdc15dfbbc0b5d6c1475161d",
    (226102, "DE"): "1fb1991d60bb081eb54cc433abee97526885606593fd4db64df08460c574c897",
}

_OVERLAP = ((226101, "AQ"), (226101, "SE"), (226101, "WQ"), (226101, "DE"),
            (226102, "WE"), (226102, "DQ"), (226102, "SQ"), (226102, "AE"))
BATCHES = dict(overlap=_OVERLAP, control=tuple(k for k in ROWS if k not in _OVERLAP),
               wq=((226101, "WQ"),))


def _source(row):
    if not isinstance(row, dict) or type(row.get("seed")) is not int or not isinstance(row.get("key"), str):
        raise ValueError("missing phase790 source")
    key = row["seed"], row["key"]
    if (key not in ROWS or ("gen2_brake_sweep" in row) != (key in _OVERLAP)
            or _digest(row) != ROWS[key]):
        raise ValueError("changed phase790 physical input")
    return key


def expand(cases, weights, *, batch="overlap"):
    """Select a single ordered panel from the concatenated 16 public inputs."""
    if (not isinstance(batch, str) or batch not in BATCHES
            or not isinstance(weights, dict) or weights.keys() != WEIGHTS.keys()
            or not isinstance(cases, (list, tuple)) or tuple(map(_source, cases)) != tuple(ROWS)):
        raise ValueError("wrong phase790 panel, input order or actor set")
    actors = {tag: _checkpoint(tag, 10, str(weights[tag]), pin) for tag, pin in WEIGHTS.items()}
    originals = dict(zip(ROWS, cases, strict=True))
    return [dict(deepcopy(originals[k]), name=tag+"-"+originals[k]["name"],
                 gen2_screen=tag, robust=actor.copy())
            for k in BATCHES[batch] for tag, actor in actors.items()]


def _check(case, label, actors):
    if (not isinstance(label, str) or label not in WEIGHTS or not isinstance(case, dict)
            or case.get("gen2_screen") != label or case.get("boot", True) is not True
            or not isinstance(case.get("name"), str) or not case["name"].startswith(label+"-")
            or not isinstance(case.get("robust"), dict)):
        raise ValueError("wrong phase790 role")
    row = case.copy()
    row.pop("boot", None)
    del row["gen2_screen"]
    actor = row.pop("robust")
    row["name"] = row["name"][len(label)+1:]
    key = _source(row)
    if label not in actors:
        actors[label] = _checkpoint(label, 10, actor.get("path"), WEIGHTS[label])
    if actor != actors[label]:
        raise ValueError("changed phase790 actor or inference mode")
    return key, row


def check_role(case, label):
    """Return the exact original row for the phase790 physical path validator."""
    return deepcopy(_check(case, label, {})[1])


def check_panel(trials, *, batch=None):
    """Reject incomplete, duplicate, mixed or reordered scene and actor pairs."""
    if (not isinstance(trials, (list, tuple)) or len(trials) not in (2, 16)
            or (batch is not None and (not isinstance(batch, str) or batch not in BATCHES))):
        raise ValueError("expected a complete phase790 practice panel")
    groups = BATCHES.values() if batch is None else [BATCHES[batch]]
    actors, order = {}, []
    for row in trials:
        label = row.get("gen2_screen") if isinstance(row, dict) else None
        key, _ = _check(row, label, actors)
        order.append((key, label))
    if (len({"boot" in row for row in trials}) != 1
            or not any(order == [(k, tag) for k in group for tag in WEIGHTS] for group in groups)):
        raise ValueError("wrong phase790 pair order or mixed panels")
