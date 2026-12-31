"""Separate fixed-body geometry from translation, yaw and foot height."""
import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_gen2_deadline_span_outcomes import foot_errors


def test_body_frame_distance():
    feet = np.array([[.20, .12, -.3], [.20, -.12, -.3],
                     [-.20, .12, -.3], [-.20, -.12, -.3]])
    local = np.repeat(feet[None], 2, axis=0)
    local[1, 0] += [.009, -.012, .02]
    local[0, 2, 2] += .04
    rows = np.zeros((2, 59))
    rows[:, 1:4] = [[.5, 1.7, .28], [1.3, -2., .31]]
    rows[:, 4:7] = [[0., 0., 90.], [-5., 2., -47.]]
    for row, positions in zip(rows, local, strict=True):
        rotation = Rotation.from_euler("xyz", row[4:7], degrees=True)
        row[44:56] = (rotation.apply(positions) + row[1:4]).ravel()
    np.testing.assert_allclose(foot_errors(rows, {"feet": feet}),
                               [[0, 0, 0, 0], [15, 0, 0, 0]], atol=1e-10)
