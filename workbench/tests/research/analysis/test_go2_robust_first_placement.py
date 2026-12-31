import json

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_first_placement import metrics


def capture():
    rows = np.zeros((226, 59))
    rows[:, 3] = .28
    rows[:, 10:14] = 50.
    rows[:, 20:32] = .2
    feet = np.array([[.2, .1, -.28], [.2, -.1, -.28],
                     [-.2, .1, -.28], [-.2, -.1, -.28]])
    rows[:, 44:56] = (feet+[0., 0., .28]).ravel()
    return dict(case=json.dumps(dict(pose="capture")), rows=rows, write=np.zeros((225,19)),
                fault="", capture_body=np.array([0., 0., .28]), capture_joints=np.full(12,.2),
                capture_feet=feet, capture_rpy=np.zeros(3), rl_options=np.empty((0,7)))


def test_capture_uses_measured_reference_and_detects_revoked_hold():
    z = capture()
    assert metrics(z, 5, {})["hold"] == 220
    z["rows"][-101, 13] = 0.
    result = metrics(z, 5, {})
    assert result["hold"] == 100
    assert result["stand_issues"] == [(125, "stand_revoked")]


def test_missing_terminal_tick_requires_fault():
    z = capture()
    z["rows"], z["write"] = z["rows"][:-1], z["write"][:-1]
    with pytest.raises(ValueError, match="incomplete"):
        metrics(z, 5, {})
    z["fault"] = "body_envelope"
    assert metrics(z, 5, {})["hold"] == 0
