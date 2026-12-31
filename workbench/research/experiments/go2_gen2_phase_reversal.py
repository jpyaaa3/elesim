"""Registered command reversals over the certified four-axis G500 paths."""
if __package__:
    from . import go2_gen2_phase_roles as phase
else:
    import go2_gen2_phase_roles as phase


WEIGHTS = phase.WEIGHTS
BATCHES = {k: phase.BATCHES[k] for k in ("overlap", "control")}


def commands(source):
    key = source["key"]
    final = [{"W": .8, "S": -.8}.get(key[0], 0.),
             {"A": .35, "D": -.35}.get(key[0], 0.), .8 if key[1] == "Q" else -.8]
    initial = final.copy()
    # Each final direction gets one translation and one yaw reversal across
    # the two batches. Switch during the returning half of the arm sweep.
    overlap = (source["seed"], key) in BATCHES["overlap"]
    axis = (0 if key[0] in "WS" else 1) if (key[1] == "Q") == overlap else 2
    initial[axis] *= -1
    half = source["gen2_probe"]["half_ticks"]
    end = source.get("gen2_brake_sweep", {}).get("last", 2*half)
    start = end - half
    tick = 2 * ((start + min(end, source["n"])) // 4)
    if not start < tick < min(end, source["n"]):
        raise ValueError("reversal outside moving interval")
    return dict(cmd=initial, switch=[[tick, final]])


def expand(cases, weights, *, batch):
    if batch not in BATCHES:
        raise ValueError("expected complete reversal batch")
    return [dict(row, **commands(row)) for row in phase.expand(cases, weights, batch=batch)]


def _strip(row):
    source = row.copy()
    supplied = {k: source.pop(k, None) for k in ("cmd", "switch")}
    if phase._digest(supplied) != phase._digest(commands(source)):
        raise ValueError("unregistered reversal")
    return source


def check_role(case, label):
    return phase.check_role(_strip(case), label)


def check_panel(trials, *, batch=None):
    if len(trials) != 16 or (batch is not None and batch not in BATCHES):
        raise ValueError("expected eight paired reversals")
    phase.check_panel([_strip(c) for c in trials], batch=batch)
