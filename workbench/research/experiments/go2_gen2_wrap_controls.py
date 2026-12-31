"""Matched v10 residual-off and preceding v9 trials for the public D100 panels."""
from copy import deepcopy

if __package__:
    from . import go2_gen2_wrap_roles as wrap
    from .go2_gen2_surface_roles import V9, _checkpoint
else:
    import go2_gen2_wrap_roles as wrap
    from go2_gen2_surface_roles import V9, _checkpoint


ROWS = wrap.ROWS
BATCHES = wrap.BATCHES
WEIGHTS = {**wrap.WEIGHTS, **{"prev"+tag[2:]: V9[tag] for tag in wrap.WEIGHTS}}
ACTORS = {"off226101": "dr226101", "off226102": "dr226102",
          "prev226101": "prev226101", "prev226102": "prev226102"}


def expand(public, weights, *, batch="base"):
    """Validate both source groups and expand the selected eight scenes in order."""
    if (not isinstance(batch, str) or batch not in BATCHES
            or not isinstance(weights, dict) or weights.keys() != WEIGHTS.keys()
            or not isinstance(public, (list, tuple)) or tuple(map(wrap._source, public)) != tuple(ROWS)):
        raise ValueError("wrong public wrap control sources, batch or weights")
    originals = dict(zip(ROWS, public, strict=True))
    actors = {tag: _checkpoint(tag, 10, str(weights[tag]), pin) for tag, pin in WEIGHTS.items()}
    trials = []
    for name in BATCHES[batch]:
        for label, tag in ACTORS.items():
            row = dict(deepcopy(originals[name]), name=label+"-"+name,
                       gen2_screen=label, robust=actors[tag].copy())
            if label.startswith("off"):
                row["ablate"] = "off"
            trials.append(row)
    return trials


def _check(case, label, actors):
    if (not isinstance(case, dict) or not isinstance(label, str) or label not in ACTORS
            or case.get("gen2_screen") != label or case.get("boot", True) is not True
            or not isinstance(case.get("name"), str) or not case["name"].startswith(label+"-")
            or not isinstance(case.get("robust"), dict)):
        raise ValueError("wrong public wrap control role")
    row = case.copy()
    row.pop("boot", None)
    del row["gen2_screen"]
    actor = row.pop("robust")
    if label.startswith("off") and row.pop("ablate", None) != "off":
        raise ValueError("missing public wrap off intervention")
    row["name"] = row["name"][len(label)+1:]
    wrap._source(row)
    tag = ACTORS[label]
    if tag not in actors:
        actors[tag] = _checkpoint(tag, 10, actor.get("path"), WEIGHTS[tag])
    if actor != actors[tag]:
        raise ValueError("changed public wrap control actor")
    return row


def check_role(case, label):
    """Return the signed physical input shared with the v10 actor."""
    return deepcopy(_check(case, label, {}))


def check_panel(trials, *, batch=None):
    """Require the two OFF rows followed by the two v9 rows at each scene."""
    if (not isinstance(trials, (list, tuple)) or len(trials) != 32
            or (batch is not None and (not isinstance(batch, str) or batch not in BATCHES))):
        raise ValueError("expected one complete public wrap control group")
    groups = BATCHES.values() if batch is None else [BATCHES[batch]]
    actors, order = {}, []
    for row in trials:
        label = row.get("gen2_screen") if isinstance(row, dict) else None
        order.append((_check(row, label, actors)["name"], label))
    if (len({"boot" in row for row in trials}) != 1
            or not any(order == [(name, label) for name in group for label in ACTORS] for group in groups)):
        raise ValueError("mixed or reordered public wrap control group")
