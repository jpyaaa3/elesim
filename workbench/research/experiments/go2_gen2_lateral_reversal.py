"""Diagnostic subsets only. Never substitute for the eight-direction gate."""
if __package__:
    from . import go2_gen2_phase_reversal as flip
else:
    import go2_gen2_phase_reversal as flip


WEIGHTS = flip.WEIGHTS
BATCHES = {batch: tuple(k for k in keys if k[1][0] in "AD"
                        and (k[1][1] == "Q") == (batch == "overlap"))
           for batch, keys in flip.BATCHES.items()}


def check_role(case, label):
    source = flip.check_role(case, label)
    if not any((source["seed"], source["key"]) in keys for keys in BATCHES.values()):
        raise ValueError("expected lateral reversal")
    return source


def expand(public, weights, *, batch):
    rows = flip.expand(public, weights, batch=batch)
    return [r for r in rows if (r["seed"], r["key"]) in BATCHES[batch]]


def check_panel(trials, *, batch=None):
    if len(trials) != 4 or (batch is not None and batch not in BATCHES):
        raise ValueError("expected two lateral reversals per actor")
    groups = BATCHES.values() if batch is None else [BATCHES[batch]]
    order = []
    for row in trials:
        role = row.get("gen2_screen")
        source = check_role(row, role)
        order.append(((source["seed"], source["key"]), role))
    if (len({"boot" in r for r in trials}) != 1 or
            not any(order == [(key, tag) for key in keys for tag in WEIGHTS] for keys in groups)):
        raise ValueError("mixed lateral reversal pairs")


def continuous_frame(previous, current, default):
    """Keep the initial CTS frame throughout an uninterrupted lateral run."""
    lateral = current[0] == 0 and current[1] != 0
    frame = previous if lateral and previous is not None else default
    return frame, frame if lateral else None
