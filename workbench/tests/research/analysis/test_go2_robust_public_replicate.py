import numpy as np
import pytest

from workbench.research.analysis.go2_robust_public_replicate import compare_control


@pytest.mark.parametrize("name", ["rows", "write", "stages", "landing_log", "route_log",
                                  "fault", "rl_clock", "rl_sensors"])
def test_masked_control_rejects_different_trajectory_or_inference_inputs(name):
    a = {k: np.zeros(2) for k in ("rows", "write", "stages", "landing_log", "route_log",
                                  "fault", "rl_clock", "rl_sensors")}
    compare_control(a, dict(a))
    with pytest.raises(AssertionError, match=name):
        compare_control(a, dict(a, **{name: np.ones(2)}))
