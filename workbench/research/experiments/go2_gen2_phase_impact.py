"""One public WQ impulse on the two frozen phase790 gripper actors.

The arm, assembly and controller receive only the original phase790 row.
An independent plan pin binds the event to the unforced source scene. The
instrumented replay is a witness for its ordinary twin, never a second scene.
"""
from copy import deepcopy

if __package__:
    from . import go2_gen2_phase_worker as phase
    from .go2_gen2_impact import parse_plan
else:
    import go2_gen2_phase_worker as phase
    from go2_gen2_impact import parse_plan


def separate(row):
    """Return an authenticated unforced input and its physics-only schedule."""
    if (not isinstance(row, dict) or row.get("gen2_replay") is not True
            or not isinstance(row.get("name"), str)
            or not isinstance(row.get("gen2_impacts"), dict)):
        raise ValueError("missing phase790 impact registration")
    source = row.copy()
    del source["gen2_replay"]
    profile = source.pop("gen2_impacts")
    suffix = "-trace" if profile.get("trace_substeps") else "-plain"
    if (not source["name"].endswith(suffix) or profile.get("stage") != 4
            or type(source.get("seed")) is not int or (source["seed"], source.get("key")) != (226101, "WQ")):
        raise ValueError("expected one phase790 WQ impact")
    source["name"] = source["name"][:-len(suffix)]
    phase.roles.check_role(source, source.get("gen2_screen"))
    (event,), _ = parse_plan(profile, source["n"] + source["tail"])
    if event.start < 1 or event.requested_ticks != 10 or event.impulse_ns != .9:
        raise ValueError("expected 0.90 N s in 100 ms after launch")
    return source, profile


def check_panel(trials):
    """Verify both measurement modes for both actors before building the plant."""
    if not isinstance(trials, (list, tuple)) or len(trials) != 4:
        raise ValueError("expected two WQ impact pairs")
    originals = []
    event_pin = None
    for i, trial in enumerate(trials):
        source, profile = separate(trial)
        pin = phase.roles._digest(profile["events"])
        if (profile["trace_substeps"] != bool(i % 2)
                or (i and pin != event_pin) or (i % 2 and source != originals[-1])):
            raise ValueError("different WQ impact replay or actor")
        event_pin = pin
        if i % 2 == 0:
            originals.append(source)
    phase.roles.check_panel(originals, batch="wq")
    return originals


def paired_cases(wq_rows, event):
    """Add one common preselected surface point, direction and onset to both actors."""
    phase.roles.check_panel(wq_rows, batch="wq")
    rows = []
    for row in wq_rows:
        for traced, suffix in ((False, "-plain"), (True, "-trace")):
            profile = dict(stage=4, events=[deepcopy(event)], trace_substeps=traced)
            rows.append(dict(deepcopy(row), name=row["name"]+suffix,
                             gen2_replay=True, gen2_impacts=profile))
    check_panel(rows)
    return rows


def assembly(ab, trials, parent):
    return phase.assembly(ab, check_panel(trials), parent)
