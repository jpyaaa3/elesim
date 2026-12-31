"""Public v15 comparisons on unloaded Home friction and reversal panels.

The isolated simulation worker only receives the experiments package. Each
panel pin binds the complete eight original D2 rows, including scene IDs,
command changes and material boundaries, without importing the planner.
"""
from copy import deepcopy

if __package__:
    from .go2_gen2_surface_roles import KEYS, _actors, _checkpoint, _digest
else:
    from go2_gen2_surface_roles import KEYS, _actors, _checkpoint, _digest


SEED = 2703227
# _digest([_digest(c) for c in materialize(stratum)[8*i:8*i+8]]) for i=0..3.
# The uniform controls used to measure the response to a boundary are excluded.
PANELS = {
    "friction": (
        "13ab73a9b40ce5d0c40e1abc39f286ed808f6d2400167e11e78c5eed23241576",
        "8c2c768d33914df717c596b513cb63d1e061a3943da88cc36196564324f94e2d",
        "e6b81560296de0df8f05cbeae0f51ed4bc21e6c4226c60ccbd3e4d92149635cd",
        "b704ad011400293b14536e48ed22e0a81cac33b576779ab0647f336f07ae92d7",
    ),
    "friction_reverse": (
        "c2c4c3e76bf6b4ec3d18e185acd0559b4ea349cb25a310375f0f29ee6a92f013",
        "ef6b31c5b216d1906ea8cd30a1d5ef24a166fd524f2ad2a209fdac292f8423d1",
        "9fa552d978ef07c4402428b94597bdc0e0ad6b3b1c05e3681d6b9361fb4fc53d",
        "2275d0f0db124b5d5a4c9abfc4fc106e7fc3d7b3a80ad33bc951d23de28b2d29",
    ),
}


def expand(cases, weights):
    """Attach the six certified checkpoints and their nine roles to one panel."""
    cases = tuple(cases)
    pins, roles = _actors(15)
    if len(cases) != len(KEYS) or set(weights) != set(pins):
        raise ValueError("incomplete unloaded panel or actor set")
    stratum = cases[0].get("stratum")
    rows = [_digest(c) for c in cases]
    panel = _digest(rows)
    if not isinstance(stratum, str) or stratum not in PANELS or panel not in PANELS[stratum]:
        raise ValueError("unregistered unloaded surface panel")
    proof = dict(seed=SEED, stratum=stratum, index=PANELS[stratum].index(panel),
                 rows=rows, version=15, weights_sha256=_digest(pins))
    specs = {tag: _checkpoint(tag, 15, str(weights[tag]), pin) for tag, pin in pins.items()}
    output = []
    for case in cases:
        for label, tag in roles.items():
            row = dict(deepcopy(case), name=label+"-"+case["name"], gen2_screen=label,
                       gen2_free_roles=deepcopy(proof))
            if tag is not None:
                row["robust"] = specs[tag].copy()
            if label.startswith("off"):
                row["ablate"] = "off"
            output.append(row)
    return output


def _check(case, label, pins, roles):
    row = case.copy()
    proof = row.pop("gen2_free_roles", None)
    stratum = row.get("stratum")
    if (not isinstance(proof, dict)
            or set(proof) != {"seed", "stratum", "index", "rows", "version", "weights_sha256"}
            or type(proof["version"]) is not int or proof["version"] != 15
            or type(proof["seed"]) is not int or proof["seed"] != SEED
            or not isinstance(stratum, str) or stratum not in PANELS or proof["stratum"] != stratum
            or type(proof["index"]) is not int or not 0 <= proof["index"] < len(PANELS[stratum])
            or not isinstance(proof["rows"], list)
            or _digest(proof["rows"]) != PANELS[stratum][proof["index"]]
            or proof["weights_sha256"] != _digest(pins)):
        raise ValueError("unregistered unloaded surface proof")
    key = row.get("key")
    if (not isinstance(label, str) or label not in roles or row.pop("gen2_screen", None) != label
            or key not in KEYS or row.pop("boot", True) is not True):
        raise ValueError("invalid unloaded surface role or boot")
    tag = roles[label]
    if tag is not None:
        spec = row.pop("robust", None)
        if not isinstance(spec, dict) or spec != _checkpoint(tag, 15, spec.get("path"), pins[tag]):
            raise ValueError("wrong unloaded surface actor")
    if label.startswith("off") and row.pop("ablate", None) != "off":
        raise ValueError("missing actor ablation")
    original = f"surface3-{stratum}-{proof['index']}-{key}"
    if row.get("name") != label+"-"+original:
        raise ValueError("wrong unloaded surface name")
    row["name"] = original
    if _digest(row) != proof["rows"][KEYS.index(key)]:
        raise ValueError("changed unloaded surface scene")


def check_role(case, label):
    """Verify a single planned or booted row, including its original D2 input."""
    _check(case, label, *_actors(15))


def check_panel(trials):
    """Require a single ordered panel and the exact same actor path per branch."""
    pins, roles = _actors(15)
    rows = tuple(trials)
    expected = [(key, label) for key in KEYS for label in roles]
    if [(c.get("key"), c.get("gen2_screen")) for c in rows] != expected:
        raise ValueError("incomplete or unordered unloaded surface panel")
    proof = rows[0].get("gen2_free_roles")
    paths = {}
    for case, (_, label) in zip(rows, expected, strict=True):
        if case.get("gen2_free_roles") != proof or ("boot" in case) != ("boot" in rows[0]):
            raise ValueError("mixed unloaded surface panels")
        _check(case, label, pins, roles)
        tag = roles[label]
        if tag is not None:
            path = case["robust"]["path"]
            if paths.setdefault(tag, path) != path:
                raise ValueError("changed unloaded surface checkpoint path")
