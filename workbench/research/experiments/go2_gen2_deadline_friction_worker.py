"""Pair a registered stage-four floor and an independently approved carrier.

SurfaceTrace receives the complete public trial. The stage-three carrier
validator receives its byte-identical donor. Neither stage can authorize the
other or change the delivered material, force or motion.
"""
import numpy as np

if __package__:
    from . import go2_gen2_carry as base
    from .go2_gen2_deadline_contract import digest
    from .go2_gen2_deadline_training_worker import _targets as approved_targets
    from .go2_gen2_surface import surface
else:
    import go2_gen2_carry as base
    from go2_gen2_deadline_contract import digest
    from go2_gen2_deadline_training_worker import _targets as approved_targets
    from go2_gen2_surface import surface


# Filled only by the owning public collector after verifying the plan.
BOUND = None
HEAD = ("name","split","scene","n","switch","gen2_restart","gen2_surface",
        "gen2_impacts","gen2_terrain")
LIMITS = {.65:.50, .95:1.05}
check_xml = base.check_xml


def contrast(spec):
    if {spec["before"],spec["after"]} != set(LIMITS):
        raise ValueError("not a 1001 boundary")
    return dict(spec,before=LIMITS[spec["before"]],after=LIMITS[spec["after"]])


def resolve(trial, bindings):
    """Reject ambiguous stage flags, then verify both independent identities."""
    code = digest(trial)
    if not bindings or code not in bindings:
        raise ValueError("unregistered friction contrast")
    bound = bindings[code]
    _, _, pair = surface(trial)
    if (trial.get("gen2_stage_four") is not True or "gen2_stage_three" in trial
            or trial.get("split")!="screen" or trial.get("tail")!=300
            or trial["gen2_surface"]!=contrast(bound["boundary"])
            or not np.array_equal(np.sort(pair),[.50,1.05])
            or not set(bound["carrier"]) <= set(HEAD) | {"gen2_stage_three"}
            or bound["carrier"].get("gen2_stage_three") is not True):
        raise ValueError("wrong floor, registration or stage")
    common = {k:v for k,v in trial.items() if k not in HEAD and k!="gen2_stage_four"}
    original = dict(common,**bound["carrier"])
    if (digest(original)!=bound["carrier_pin"] or original["n"]>trial["n"]
            or "gen2_stage_four" in original or original.get("split")!="train"):
        raise ValueError("different approved stage-three carrier")
    base.validate(original)
    return original


def validate(source):
    return base.validate(resolve(source,BOUND))


def _targets(source):
    return approved_targets(resolve(source,BOUND))


def common_plant(trials):
    return base.common_plant([resolve(trial,BOUND) for trial in trials])


class HeldTrace(base.HeldTrace):
    def __init__(self, ab, robot, arms, case):
        super().__init__(ab,robot,arms,resolve(case,BOUND))
