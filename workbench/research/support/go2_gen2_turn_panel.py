"""Public M2 turn reversals with the exact phase790 arm and material clocks.

The 16 rows are development probes. Loading an arm certificate always uses
the original unsigned row, while the walking controller gets the changed
request. Neither registration qualifies as evidence of a delivered switch.
"""
from copy import deepcopy

from ..experiments import go2_gen2_phase_roles as phase
from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_surface_phase_path import trajectory
from ..experiments.go2_gen2_turn_roles import ORIGINAL_SCENES, source
from ..experiments.go2_robust_factor_design import COMMANDS
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_unloaded import _prior, _record

# Even 100 Hz ticks change the command on an actor update. Three actor
# steps between directions span the 24-step cycle. Offsetting by eleven
# steps gives each paired direction a distinct, nearly opposite phase.
TICKS = {
    (seed, key): 252 + (offset + 6*COMMANDS.index(key)) % 48
    for batch, offset in (("overlap", 22), ("control", 0))
    for seed, key in sorted(phase.BATCHES[batch], key=lambda pair: COMMANDS.index(pair[1]))
}


def _turn(original):
    key = phase._source(original)
    target = velocity(key[1])
    target[2] *= -1.
    case = dict(deepcopy(original), name="turn-"+original["name"], switch=[[TICKS[key], target.tolist()]])
    if "gen2_brake_sweep" in original:
        # The retimed arm continues after release. Keep the earlier turn
        # in the canonical scene while appending zero drive at release.
        arm = trajectory(original)
        physical = dict(case, gen2_probe=dict(case["gen2_probe"], q=arm),
                        n=len(arm), switch=case["switch"]+[[case["n"], [0., 0., 0.]]])
        del physical["gen2_brake_sweep"]
        case["scene"] = scene_id(physical)
    else:
        case["scene"] = scene_id(case)
    return case


def restore(row):
    """Recover the frozen physical input after checking the full turn row."""
    original = source(row)
    if phase._digest(_turn(original)) != phase._digest(row):
        raise ValueError("changed turn plan")
    return original


def materialize(cases, *, exposed=()):
    """Take signed 226101 then 226102 rows and return overlap then control."""
    if not isinstance(cases, (list, tuple)) or tuple(map(phase._source, cases)) != tuple(phase.ROWS):
        raise ValueError("expected the original phase790 panel")
    sources = dict(zip(phase.ROWS, cases, strict=True))
    seen = _prior(exposed) | {c["scene"] for c in cases}
    rows = []
    for key in TICKS:
        original = sources[key]
        row = _turn(original)
        if row["scene"] in seen or original["scene"] != ORIGINAL_SCENES[key]:
            raise ValueError("duplicate or previously exposed turn scene")
        # Check the scored 100 Hz drive and nominal material crossing,
        # leaving actual foot exposure to the physics readback.
        _record(row)
        seen.add(row["scene"])
        rows.append(row)
    return rows
