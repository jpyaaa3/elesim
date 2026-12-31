"""A diagnostic pair from wrap899base. This cannot authorize a full panel."""

if __package__:
    from . import go2_gen2_wrap_roles as wrap
else:
    import go2_gen2_wrap_roles as wrap


WEIGHTS = wrap.WEIGHTS
BATCHES = {name.rsplit("-", 1)[1]: (name,) for name in wrap.BATCHES["base"]}


def expand(public, weights, *, batch="WE"):
    """Validate the original public inputs and select both actors without retagging."""
    if not isinstance(batch, str) or batch not in BATCHES:
        raise ValueError("expected one registered base direction")
    full = wrap.expand(public, weights, batch="base")
    wrap.check_panel(full, batch="base")
    pair = [case for case in full if case["key"] == batch]
    check_panel(pair, batch=batch)
    return pair


def check_role(case, label):
    original = wrap.check_role(case, label)
    if original["name"] not in wrap.BATCHES["base"]:
        raise ValueError("expected an original wrap899base scene")
    return original


def check_panel(trials, *, batch=None):
    """Reject mixed scenes, launch states, reordered actors and partial pairs."""
    if (not isinstance(trials, (tuple, list)) or len(trials) != len(WEIGHTS)
            or (batch is not None and (not isinstance(batch, str) or batch not in BATCHES))):
        raise ValueError("expected one diagnostic wrap pair")
    first, second = [check_role(c, tag) for c, tag in zip(trials, WEIGHTS, strict=True)]
    if (first != second or ("boot" in trials[0]) != ("boot" in trials[1])
            or (batch is not None and (first["name"],) != BATCHES[batch])):
        raise ValueError("mixed diagnostic wrap inputs")
