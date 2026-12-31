"""Sparse stereo registration must use the pair that measured each landmark."""
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam import odometry
from elesim_pilot.slam.recording import Observation
from elesim_pilot.slam.tracker import Tracker


K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
BASELINE = .063
WALL_Z = K[0, 0] * BASELINE / 5.5


class _Wrist:
    digest = "planar"

    def __call__(self, q):
        return np.eye(4)


@pytest.fixture(scope="module")
def wall():
    texture = np.random.default_rng(588).integers(0, 256, (240, 320, 3), np.uint8)
    left = cv2.GaussianBlur(texture, (5, 5), .8)

    def view(camera):
        transform = np.linalg.inv(camera)
        warp = transform[:3, :3] + np.outer(transform[:3, 3], [0., 0., 1./WALL_Z])
        return cv2.warpPerspective(left, K @ warp @ np.linalg.inv(K), (320, 240))

    offset = np.eye(4)
    offset[0, 3] = BASELINE
    motion = np.eye(4)
    motion[:3, :3] = Rotation.from_euler("xyz", [1.2, 3., 1.5], degrees=True).as_matrix()
    motion[:3, 3] = [.105, -.025, .018]
    return left, view(offset), view(motion), view(motion @ offset), motion


def test_tracker_refines_only_old_stereo_landmarks_and_preserves_preview_depth(wall, monkeypatch):
    old, right, new, new_right, truth = wall
    tracker = Tracker(_Wrist(), dict(calibration="planar", T_BL=None, baseline_m=BASELINE), "stereo")
    seen = []
    refine = odometry.refine_disparity

    def audit(left, partner, uv, depths, scale, *, require_patch):
        np.testing.assert_array_equal(partner, cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))
        assert require_patch and 12 <= len(uv) <= 900
        x, y = uv.astype(int).T
        np.testing.assert_array_equal(depths, before[y, x])
        assert np.all(depths > 0.)
        seen.append(scale)
        return refine(left, partner, uv, depths, scale, require_patch=require_patch)

    monkeypatch.setattr(odometry, "refine_disparity", audit)
    first = Observation(0, 1., np.zeros(4), old, K, right_bgr=right, right_K=K)
    assert tracker.push(first) is not None and not seen
    previous = tracker.last.depth
    before = previous.copy()
    second = Observation(1, 1.1, np.zeros(4), new, K, right_bgr=new_right, right_K=K)
    fit = tracker.push(second)
    assert seen == [K[0, 0] * BASELINE]
    np.testing.assert_array_equal(previous, before)
    np.testing.assert_allclose(fit, truth, atol=.004)


def test_fractional_disparity_corrects_quantized_depth_without_filling_holes(wall):
    old, right, new, _, truth = wall
    depth = np.full(old.shape[:2], K[0, 0] * BASELINE / 6., np.float32)
    depth[:, :45] = 0.
    options = dict(old_right_bgr=right, baseline_m=BASELINE)
    fit = odometry.rgbd_motion(old, depth, new, K, **options)
    np.testing.assert_allclose(fit, truth, atol=.004)
    assert not depth[:, :45].any()
    with pytest.raises(ValueError, match="no textured features"):
        odometry.rgbd_motion(old, depth * 0., new, K, **options)


def test_rejected_disparities_are_counted_against_overlap(wall, monkeypatch):
    old, right, _, _, _ = wall
    depth = np.full(old.shape[:2], WALL_Z, np.float32)

    def sparse(left, partner, pixels, values, scale, **kwargs):
        # These matches would individually support a perfect zero motion.
        keep = np.arange(len(pixels)) % 10 == 0
        assert keep.sum() > 12
        return keep, values[keep]

    monkeypatch.setattr(odometry, "refine_disparity", sparse)
    with pytest.raises(odometry.InsufficientImageOverlap):
        odometry.rgbd_motion(old, depth, old, K, old_right_bgr=right, baseline_m=BASELINE)
    np.testing.assert_allclose(odometry.rgbd_motion(old, depth, old, K), np.eye(4), atol=1e-6)


def test_incomplete_or_inconsistent_stereo_inputs_cannot_be_used_as_rgbd(wall):
    old, right, new, _, _ = wall
    depth = np.full(old.shape[:2], WALL_Z, np.float32)
    for image in (None, right[:, :-1], right.astype(float)):
        with pytest.raises(ValueError, match="right BGR"):
            odometry.rgbd_motion(old, depth, new, K, old_right_bgr=image, baseline_m=BASELINE)
    for baseline in (None, 0., True, np.nan):
        with pytest.raises(ValueError, match="stereo baseline"):
            odometry.rgbd_motion(old, depth, new, K, old_right_bgr=right, baseline_m=baseline)
    with pytest.raises(ValueError, match="too few visible features"):
        odometry.rgbd_motion(old, depth, new, K, old_right_bgr=np.zeros_like(right), baseline_m=BASELINE)
