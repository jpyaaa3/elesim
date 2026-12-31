"""Replay one diagnostic pair from wrap899novel without granting panel admission."""

if __package__:
    from . import go2_gen2_wrap_roles as wrap
else:
    import go2_gen2_wrap_roles as wrap


WEIGHTS = wrap.WEIGHTS
BATCHES = {name.rsplit("-", 1)[1]: (name,) for name in wrap.BATCHES["novel"]}


def expand(public, weights, *, batch="WQ"):
    """Require the complete registered input and both actors before selection."""
    if not isinstance(batch, str) or batch not in BATCHES:
        raise ValueError("expected one registered novel direction")
    full = wrap.expand(public, weights, batch="novel")
    wrap.check_panel(full, batch="novel")
    pair = [case for case in full if case["key"] == batch]
    check_panel(pair, batch=batch)
    return pair


def check_role(case, label):
    original = wrap.check_role(case, label)
    if original["name"] not in wrap.BATCHES["novel"]:
        raise ValueError("expected an original wrap899novel scene")
    return original


def check_panel(trials, *, batch=None):
    """Require both registered actors in order at the same novel launch."""
    if (not isinstance(trials, (tuple, list)) or len(trials) != len(WEIGHTS)
            or (batch is not None and (not isinstance(batch, str) or batch not in BATCHES))):
        raise ValueError("expected one diagnostic novel pair")
    first, second = [check_role(c, tag) for c, tag in zip(trials, WEIGHTS, strict=True)]
    if (first != second or ("boot" in trials[0]) != ("boot" in trials[1])
            or (batch is not None and (first["name"],) != BATCHES[batch])):
        raise ValueError("mixed diagnostic novel inputs")
