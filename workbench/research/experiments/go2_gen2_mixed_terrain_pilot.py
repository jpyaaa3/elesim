"""Public instrumentation pilot, two frozen DR actors per Gen2 heightfield.

Only the *arm* retains the phase790 WQ clock, including its 100 post-release
ticks.  The body walks straight W and brakes, with a world-x material boundary.
The measured replay is an instrumentation control, never another exposure.
"""
from copy import deepcopy

if __package__:
    from . import go2_gen2_phase_roles as phase
    from .go2_gen2_impact import parse_plan
    from .go2_gen2_mixed_terrain import profile
else:
    import go2_gen2_phase_roles as phase
    from go2_gen2_impact import parse_plan
    from go2_gen2_mixed_terrain import profile


WEIGHTS = phase.WEIGHTS
BATCHES = ("climb", "undulation")
MODES = ("idle", "plain", "trace")


def body_event():
    # Contact point and normal of the exposed base patch from register878.
    # With zero commanded yaw the world force is from robot left to right.
    return dict(region="body", link="base", start=280, requested_ticks=10,
                point_local_m=[-.11291203996021885, .046750000000000125, .056935944041858304],
                outward_local=[4.64177819870483e-17, 1.0000000000000002, 1.943550952873456e-18],
                direction_world=[0., -1., 0.], impulse_ns=.9)


def _pilot(original, batch, mode):
    if batch not in BATCHES or mode not in MODES:
        raise ValueError("unregistered Gen2 terrain batch or instrumentation mode")
    t = profile(batch, "W", 2. if batch == "climb" else 5.)
    row = dict(deepcopy(original), name=original["name"]+"-mixed-"+batch+"-W-"+mode,
               key="W", gen2_replay=True, gen2_terrain=t,
               gen2_surface=dict(normal=[1., 0.], offset_m=1.2, before=.8, after=.70))
    if mode != "idle":
        row["gen2_impacts"] = dict(stage=4, events=[body_event()], trace_substeps=mode == "trace")
        parse_plan(row["gen2_impacts"], row["n"]+row["tail"])
    return row


def expand(cases, weights, *, batch="climb"):
    return [_pilot(row, batch, mode) for row in phase.expand(cases, weights, batch="wq")
            for mode in MODES]


def _original(case):
    if (not isinstance(case, dict) or not isinstance(case.get("name"), str)
            or not isinstance(case.get("gen2_terrain"), dict)):
        raise ValueError("missing terrain instrumentation role")
    batch = case["gen2_terrain"].get("kind")
    mode = case["name"].rsplit("-", 1)[-1]
    if batch not in BATCHES or mode not in MODES:
        raise ValueError("wrong terrain instrumentation role")
    orig = dict(case, key="WQ", name=case["name"].removesuffix("-mixed-"+batch+"-W-"+mode),
                gen2_surface=dict(normal=[1., 0.], offset_m=0., before=.762425, after=.762425))
    for field in ("gen2_terrain", "gen2_impacts", "gen2_replay"):
        orig.pop(field, None)
    if (orig.get("seed") != 226101
            or phase._digest(_pilot(orig, batch, mode)) != phase._digest(case)):
        raise ValueError("changed terrain, W command, impact or source registration")
    return orig, batch, mode


def check_role(case, label):
    """Give only the exact registered gripper row to the arm path validator."""
    return phase.check_role(_original(case)[0], label)


def check_panel(trials, *, batch=None):
    if not isinstance(trials, (tuple, list)) or len(trials) != len(WEIGHTS)*len(MODES):
        raise ValueError("expected both DR actors and their unforced and paired forced rows")
    originals = []
    for i, case in enumerate(trials):
        orig, kind, mode = _original(case)
        if batch is None:
            batch = kind
        if kind != batch or mode != MODES[i % len(MODES)]:
            raise ValueError("mixed terrain process or incomplete instrumentation pair")
        if mode == "idle":
            originals.append(orig)
        elif orig != originals[-1]:
            raise ValueError("changed actor or source within instrumentation triple")
    phase.check_panel(originals, batch="wq")
