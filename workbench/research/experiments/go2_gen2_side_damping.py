"""Carry horizontal damping into Stand after a lateral landing rebound."""
from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER

if __package__:
    from .go2_gen2_loaded_release import damp_supported_hold
    from .go2_repair_finish import _reaction_torque
else:
    from go2_gen2_loaded_release import damp_supported_hold
    from go2_repair_finish import _reaction_torque


def damp_side(brake):
    """Use the forward brake's bounded damper once the footprint is secure."""

    class DampedSide(brake):
        def command(self, sample, tau):
            goal = super().command(sample, tau)
            floor = getattr(self, "floor_return", None)
            if (goal is None or not self.hold or self.fault or len(self.done) != 4
                    or floor is None or not floor.rebound):
                return goal
            return damp_supported_hold(self, sample, goal, _reaction_torque, LEG_ORDER)

    return DampedSide
