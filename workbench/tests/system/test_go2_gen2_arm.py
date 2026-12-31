"""Static geometry checks against Pilot and Sim with explicit role roots."""
import json

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_arm import CAPTURE, HOME, diagnose, samples


@pytest.mark.parametrize("name,active", [
    ("hold", []), ("linear", [0]), ("roll", [1]), ("four", [0, 1, 2, 3]),
    ("capture", [0, 1, 2, 3]),
])
def test_mover_units_and_reversal(name, active):
    q = samples(name)
    assert q.shape == (301, 4)
    np.testing.assert_array_equal(q, q[::-1])
    np.testing.assert_array_equal(q[0], HOME)
    assert np.flatnonzero(np.ptp(q, axis=0)).tolist() == active
    assert np.max(np.abs(q[:, 2:])) <= np.deg2rad(36)
    np.testing.assert_allclose(q[30], q[0]+.05792*(q[150]-q[0]), atol=1e-12)
    if name == "capture":
        np.testing.assert_array_equal(q[150], CAPTURE)


@pytest.mark.parametrize("ticks", [0, -1, True, 2.1])
def test_invalid_duration(ticks):
    with pytest.raises(ValueError):
        samples("linear", ticks)


def test_static_checks_are_separate_from_physics_and_single_goal_admission():
    result = diagnose()
    json.dumps(result, allow_nan=False)
    assert not result["verified_dynamic"]
    assert not result["verified_servo"]
    assert not result["verified_operator_admission"]
    for name, metrics in result["paths"].items():
        assert metrics["sim_samples"]["accepted"]
        assert min(metrics["body_floor_min_mm"]) > 20
        assert metrics["legacy_segment"]["accepted"]
        assert metrics["pilot_tickwise"]["accepted"]
        if name == "capture":
            assert not metrics["pilot_direct"]["accepted"]
            assert "gripper_claw_right" in metrics["pilot_direct"]["reason"]
        else:
            assert metrics["pilot_direct"]["accepted"]
