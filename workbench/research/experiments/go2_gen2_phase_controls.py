"""Public gripper controls with v10 residuals off and the preceding v9 actors.

Only the role reader changes in the isolated phase790 worker. The physical
source, timed arm path and plant must be identical to the measured v10 rows.
"""
from copy import deepcopy

if __package__:
    from . import go2_gen2_phase_roles as phase
    from .go2_gen2_surface_roles import V9, _checkpoint
else:
    import go2_gen2_phase_roles as phase
    from go2_gen2_surface_roles import V9, _checkpoint


ROWS = phase.ROWS
BATCHES = {key: phase.BATCHES[key] for key in ("overlap", "control")}
WEIGHTS = {**phase.WEIGHTS, **{"prev"+tag[2:]: V9[tag] for tag in phase.WEIGHTS}}
ACTORS = {"off226101": "dr226101", "off226102": "dr226102",
          "prev226101": "prev226101", "prev226102": "prev226102"}


def expand(public, weights, *, batch="overlap"):
    """Build one complete 8-scene panel in the frozen acquisition order."""
    if (not isinstance(batch, str) or batch not in BATCHES
            or not isinstance(weights, dict) or weights.keys() != WEIGHTS.keys()
            or not isinstance(public, (list, tuple)) or tuple(map(phase._source, public)) != tuple(ROWS)):
        raise ValueError("wrong phase790 control sources, batch or weights")
    originals = dict(zip(ROWS, public, strict=True))
    actors = {tag: _checkpoint(tag, 10, str(weights[tag]), pin) for tag, pin in WEIGHTS.items()}
    result = []
    for key in BATCHES[batch]:
        for label, tag in ACTORS.items():
            source = originals[key]
            row = dict(deepcopy(source), name=label+"-"+source["name"],
                       gen2_screen=label, robust=actors[tag].copy())
            if label.startswith("off"):
                row["ablate"] = "off"
            result.append(row)
    return result


def _check(case, label, actors):
    if (not isinstance(label, str) or label not in ACTORS or not isinstance(case, dict)
            or case.get("gen2_screen") != label or case.get("boot", True) is not True
            or not isinstance(case.get("name"), str) or not case["name"].startswith(label+"-")
            or not isinstance(case.get("robust"), dict)):
        raise ValueError("wrong phase790 control role")
    row = case.copy()
    row.pop("boot", None)
    del row["gen2_screen"]
    actor = row.pop("robust")
    if label.startswith("off") and row.pop("ablate", None) != "off":
        raise ValueError("missing phase790 off intervention")
    row["name"] = row["name"][len(label)+1:]
    key = phase._source(row)
    tag = ACTORS[label]
    if tag not in actors:
        actors[tag] = _checkpoint(tag, 10, actor.get("path"), WEIGHTS[tag])
    if actor != actors[tag]:
        raise ValueError("changed phase790 control actor or inference mode")
    return key, row


def check_role(case, label):
    """Reconstruct the bound source for the unchanged arm and load validators."""
    return deepcopy(_check(case, label, {})[1])


def check_panel(trials, *, batch=None):
    """Reject incomplete, mixed, reordered or substituted control groups."""
    if (not isinstance(trials, (list, tuple)) or len(trials) != 32
            or (batch is not None and (not isinstance(batch, str) or batch not in BATCHES))):
        raise ValueError("expected one complete phase790 control panel")
    groups = BATCHES.values() if batch is None else [BATCHES[batch]]
    actors, order = {}, []
    for row in trials:
        label = row.get("gen2_screen") if isinstance(row, dict) else None
        key, _ = _check(row, label, actors)
        order.append((key, label))
    if (len({"boot" in row for row in trials}) != 1
            or not any(order == [(k, label) for k in group for label in ACTORS] for group in groups)):
        raise ValueError("wrong phase790 control order or mixed panels")
