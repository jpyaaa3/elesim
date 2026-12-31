"""Bind both frozen v10 actors to two public 1 kg D100 carriage groups."""
from copy import deepcopy

if __package__:
    from .go2_gen2_phase_roles import WEIGHTS
    from .go2_gen2_surface_roles import _checkpoint, _digest
else:
    from go2_gen2_phase_roles import WEIGHTS
    from go2_gen2_surface_roles import _checkpoint, _digest


# Full unsigned wrap895 rows in acquisition order, including XML, clearance
# certificates, actuator targets, material schedule and release clock.
ROWS = {
    "surface3-carry-3-WQ": "b6c5a05ade627a7739a04d8b30d3e4df74799ed254f7de9212642bae79a96638",
    "surface3-carry-3-WE": "492e37df16211e5f525372d8ec5832595c5b05cf5dadf8c4d43419560b9b32c4",
    "surface3-carry-3-SQ": "533bb1008a6ed819a0486135611e0e22b1a27677b5cb5375f2a877a3ec03298b",
    "surface3-carry-3-SE": "787d11d686edc16ad522ff3c836159758fb25ca730c2c7b1f773c1bd9a3a4ae9",
    "surface3-carry-3-AQ": "d2c0ff43fe27791b5b7607cab8094f2bf96d3e5d97a331bb5bbfd3880784d168",
    "surface3-carry-3-AE": "93dbe250a179738ee667294c239dc44a42923f44902642c1dcd965474ed83dfb",
    "surface3-carry-3-DQ": "738b8ecebf07e31ba8dc173dea537903e1739c10c79c03c07a3bcadc4ade6a01",
    "surface3-carry-3-DE": "15d21244ab4f74d6be32b23a63f82105bda86cb2650f73489fe2eab28238dbfb",
    "surface3-carry-3-2703892-WQ": "1b1e18b78e3dd503c550f3154f2f5531df689ca915beefdb647d78f2274b6faa",
    "surface3-carry-3-2703892-WE": "18bee9e3607733a84cde46fa9e86ccb7acb8c6517266c8998228ca5504c6a6f5",
    "surface3-carry-3-2703892-SQ": "9c2671fa62b369625b734eba42a0d86efe866585659c7eee2a438ae200c0b446",
    "surface3-carry-3-2703892-SE": "581712bce9fb804fc79eb964ecc1912e1d12fcb0e32ccd76dec2fb95f72b6104",
    "surface3-carry-3-2703892-AQ": "6f979faffc61c33d072191536323ad851525db825bd4c077b646e4876f0dd21a",
    "surface3-carry-3-2703892-AE": "3f49d5932ea12317c701e8886c6c0d16ca6c3b39d7d279f0158aac5bb39b9141",
    "surface3-carry-3-2703892-DQ": "bd14a013830e4d1c4f53fe7f4f01087dc3efee45cf1552c382406f5260fb4f62",
    "surface3-carry-3-2703892-DE": "095557865af1b0dc8233c38898b57f3d5ffeb906deec0e57ddb1b78aae0c568d",
}
BATCHES = dict(base=tuple(ROWS)[:8], novel=tuple(ROWS)[8:])


def _source(row):
    name = row.get("name") if isinstance(row, dict) else None
    if not isinstance(name, str) or name not in ROWS or _digest(row) != ROWS[name]:
        raise ValueError("changed public wrap input")
    return name


def expand(cases, weights, *, batch="base"):
    """Require all sixteen source rows before selecting either ordered group."""
    if (not isinstance(batch, str) or batch not in BATCHES
            or not isinstance(weights, dict) or weights.keys() != WEIGHTS.keys()
            or not isinstance(cases, (list, tuple)) or tuple(map(_source, cases)) != tuple(ROWS)):
        raise ValueError("wrong public wrap panel or actors")
    actors = {tag: _checkpoint(tag, 10, str(weights[tag]), pin) for tag, pin in WEIGHTS.items()}
    originals = dict(zip(ROWS, cases, strict=True))
    return [dict(deepcopy(originals[name]), name=tag+"-"+name, gen2_screen=tag, robust=actor.copy())
            for name in BATCHES[batch] for tag, actor in actors.items()]


def _check(case, label, actors):
    if (not isinstance(case, dict) or not isinstance(label, str) or label not in WEIGHTS
            or case.get("gen2_screen") != label or case.get("boot", True) is not True
            or not isinstance(case.get("name"), str) or not case["name"].startswith(label+"-")
            or not isinstance(case.get("robust"), dict)):
        raise ValueError("wrong public wrap role")
    row = case.copy()
    row.pop("boot", None)
    del row["gen2_screen"]
    actor = row.pop("robust")
    row["name"] = row["name"][len(label)+1:]
    _source(row)
    if label not in actors:
        actors[label] = _checkpoint(label, 10, actor.get("path"), WEIGHTS[label])
    if actor != actors[label]:
        raise ValueError("changed public wrap actor")
    return row


def check_role(case, label):
    """Recover the original stage-three input for the rail and load validators."""
    return deepcopy(_check(case, label, {}))


def check_panel(trials, *, batch=None):
    """Require both actors in sequence at every scene of the same group."""
    if (not isinstance(trials, (list, tuple)) or len(trials) != 16
            or (batch is not None and (not isinstance(batch, str) or batch not in BATCHES))):
        raise ValueError("expected one complete public wrap group")
    groups = BATCHES.values() if batch is None else [BATCHES[batch]]
    actors, order = {}, []
    for row in trials:
        label = row.get("gen2_screen") if isinstance(row, dict) else None
        order.append((_check(row, label, actors)["name"], label))
    if (len({"boot" in row for row in trials}) != 1
            or not any(order == [(name, tag) for name in group for tag in WEIGHTS] for group in groups)):
        raise ValueError("mixed or reordered public wrap group")
