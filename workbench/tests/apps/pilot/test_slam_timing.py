from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.timing import ClockFit, JointHistory, StereoPairs, rectified_camera


SOURCE = dict(source="robot", boot="boot1")


def test_session_clock_fit_keeps_drift_and_rejects_invalid_samples():
    raw = np.arange(129.) + 1720000000.
    reference = (raw - raw[0]) * 1.00001 + 42
    model = ClockFit.fit(raw, reference, max_residual_s=.001)
    assert model.correct(raw[8] + .5) == pytest.approx(42 + 8.5 * 1.00001)
    assert model.rate == pytest.approx(1.00001)
    with pytest.raises(ValueError, match="missing"):
        model.correct(0)
    with pytest.raises(ValueError, match="discontinuous"):
        ClockFit.fit(raw[::-1], reference, max_residual_s=.001)
    reference[42] += .01
    with pytest.raises(ValueError, match="synchronization"):
        ClockFit.fit(raw, reference, max_residual_s=.001)


def test_history_interpolates_measured_angles_across_pi_and_rejects_bad_routes():
    history = JointHistory(max_gap_s=.04, capacity=2)
    first = [.05, np.pi-.02, -.1, .1]
    history.add(1., first, **SOURCE)
    history.add(1.02, [.07, -np.pi+.02, -.08, .08], **SOURCE)
    np.testing.assert_allclose(history.at(1.01, **SOURCE), [.06, np.pi, -.09, .09])
    np.testing.assert_array_equal(history.at(1., **SOURCE), first)
    with pytest.raises(ValueError, match="measurement"):
        history.add(1.03, first, q_source="commanded", **SOURCE)
    with pytest.raises(ValueError, match="boot"):
        history.add(1.04, first, source="robot", boot="boot2")
    with pytest.raises(ValueError, match="unbracketed"):
        history.at(1.03, **SOURCE)
    history.add(1.09, first, **SOURCE)
    with pytest.raises(ValueError, match="unbracketed"):
        history.at(1., **SOURCE)
    with pytest.raises(ValueError, match="gap"):
        history.at(1.04, **SOURCE)
    history.clear()
    with pytest.raises(ValueError, match="source"):
        history.at(1.09, **SOURCE)


def eye(seq, **overrides):
    return SimpleNamespace(**(dict(source_id="robot", source_boot_id="boot1", calibration_id="pair",
                                   seq=seq, ts=seq*.01) | overrides))


def test_left_right_topics_never_match_across_grabs_or_sessions():
    pairer = StereoPairs(**SOURCE, calibration="pair", capacity=2)
    assert pairer.push("left", eye(1)) is None
    right = eye(2)
    left = eye(2)
    assert pairer.push("right", right) is None
    with pytest.raises(ValueError, match="session"):
        pairer.push("left", eye(2, source_boot_id="boot2"))
    assert pairer.push("left", left) == (left, right)
    assert pairer.push("right", eye(1)) is None
    assert pairer.push("left", eye(3)) is None
    with pytest.raises(ValueError, match="conflicting"):
        pairer.push("right", eye(3, ts=.0301))
    for seq in (4, 5, 6, 40):
        assert pairer.push("right", eye(seq)) is None
    assert pairer.push("left", eye(6)) is None
    assert pairer.dropped >= 4


def test_rotation_recovers_positive_disparity_and_identical_depth_correspondence():
    published = np.zeros((4, 9, 3), np.uint8)
    published[1, 2] = (51, 7, 33)
    K = np.array([[40., 0., 3.5], [0., 35., 1.25], [0., 0., 1.]])
    left, intrinsics = rectified_camera(published, K, rotate_180=True)
    right, _ = rectified_camera(np.roll(published, 2, axis=1), K, rotate_180=True)
    depth, _ = rectified_camera(published[:, :, 0], K, rotate_180=True)
    assert left[2, 6, 0] == right[2, 4, 0] == depth[2, 6] == 51
    np.testing.assert_array_equal(intrinsics[:2, 2], [4.5, 1.75])
    np.testing.assert_array_equal(K[:2, 2], [3.5, 1.25])
