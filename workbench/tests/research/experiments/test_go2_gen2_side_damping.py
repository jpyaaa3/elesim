"""The side damper must preserve the existing contact and hold guards."""
import numpy as np
import pytest

from workbench.research.experiments.go2_compound_finish import LoadedFinish
from workbench.research.experiments.go2_floor_return import FloorReturn
from workbench.research.experiments.go2_gen2_loaded_gait import LastStep
from workbench.research.experiments.go2_gen2_side_damping import damp_side
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


def holding(cls):
    s, old = setup_brake()
    b = damp_side(cls)(old.ref, old.stand)
    b.age, b.done, b.hold, b.phase = 40, [3, 0, 2, 1], True, "hold"
    b.floor_return = FloorReturn()
    s.world_velocity[0] = [.015, -.025, 0.]
    return s, b


@pytest.mark.parametrize("cls", [LastStep, LoadedFinish])
def test_only_after_rebound_bounded_symmetric_and_fades(cls):
    sample, brake = holding(cls)
    neutral = brake.stand.ravel()
    def delta():
        return brake.command(sample, np.zeros(12)) - neutral

    np.testing.assert_array_equal(delta(), 0.)
    assert not hasattr(brake, "hold_begin")
    brake.floor_return.rebound = True
    first = delta()
    assert 0 < np.max(abs(first)) <= .005000001
    sample.world_velocity *= -1.
    np.testing.assert_allclose(delta(), -first, atol=1e-15)
    brake.age = brake.hold_begin + 27
    np.testing.assert_allclose(delta(), -.5 * first, atol=1e-15)
    brake.age = brake.hold_begin + 31
    np.testing.assert_array_equal(delta(), 0.)


@pytest.mark.parametrize("leg", range(4))
def test_contact_loss_still_triggers_protection(leg):
    sample, brake = holding(LastStep)
    brake.floor_return.rebound = True
    sample.loads[0, leg] = 5.
    goal = brake.command(sample, np.zeros(12))
    np.testing.assert_array_equal(goal, brake.stand.ravel())
    assert brake.fault == "unloaded_stand"
