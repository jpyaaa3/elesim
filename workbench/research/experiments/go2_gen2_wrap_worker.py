"""Execute the two registered wrapped-load panels with the existing rail plant."""
import numpy as np

if __package__:
    from . import go2_gen2_carry as carry
    from . import go2_gen2_wrap_roles as roles
    from .go2_gen2_physics import trajectory
else:
    import go2_gen2_carry as carry
    import go2_gen2_wrap_roles as roles
    from go2_gen2_physics import trajectory


def _original(case):
    return roles.check_role(case, case.get("gen2_screen"))


def _panel(trials):
    trials = tuple(trials)
    roles.check_panel(trials)
    return [_original(c) for c in trials]


def validate(case):
    return carry.validate(_original(case))


def arm_targets(case):
    # The servo consumes the sweep itself. The transport certificate also
    # includes the initial settling and post-release hold.
    original = _original(case)
    initial = carry.validate(original)
    targets = trajectory(original)
    if not np.array_equal(targets[0], initial):
        raise ValueError("different wrap launch pose")
    return targets


def common_plant(trials):
    return carry.common_plant(_panel(trials))


def assembly(ab, trials, parent):
    return carry.assembly(ab, _panel(trials), parent)


class HeldTrace(carry.HeldTrace):
    def __init__(self, ab, robot, arms, case):
        super().__init__(ab, robot, arms, _original(case))
