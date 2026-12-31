"""Masked wrist measurements must not influence tracking, maps or colours."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from elesim_pilot.slam import inspection
from elesim_pilot.slam.continuity import ImageTracks
from elesim_pilot.slam.geometry import unproject
from elesim_pilot.slam.image_mask import mask_depth
from elesim_pilot.slam.odometry import rgbd_motion, stereo_depth
from elesim_pilot.slam.reconstruct import reconstruct
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import replay
from elesim_pilot.slam.subpixel import refine_map_depth
from elesim_pilot.slam.texture import bake_texture
from elesim_pilot.slam.tracker import Sample
from elesim_pilot.slam.visual_recovery import derotated_motion


_K = np.array([[250., 0., 159.5], [0., 250., 119.5], [0., 0., 1.]])
_BASELINE = .064
_SHAPE = (240, 320)


class _Wrist:
    digest = "fixture"

    def __call__(self, q):
        return np.eye(4)


def _pair():
    field = np.random.default_rng(17).integers(0, 256, (*_SHAPE, 3), np.uint8)
    left = cv2.GaussianBlur(field, (5, 5), .8)
    right = np.roll(left, -8, axis=1)
    a, b = np.ones((2, *_SHAPE), bool)
    a[50:200, 86:120] = False
    b[45:140, 174:210] = False
    return Observation(1, 1., np.zeros(4), left, _K, np.full(_SHAPE, 2., np.float32),
                       right, right_K=_K, valid_mask=a, right_valid_mask=b, mask_model="fixture")


@pytest.mark.parametrize("pad", [False, True])
def test_stereo_checks_each_eye_at_its_own_pixel_and_ignores_hidden_rgb(pad):
    frame = _pair()
    left, right = frame.bgr, frame.right_bgr
    masks = dict(valid_mask=frame.valid_mask, right_valid_mask=frame.right_valid_mask)
    depth = stereo_depth(left, right, _K, _BASELINE, pad_search=pad, **masks)
    refined = refine_map_depth(left, right, depth, 16., 4, **masks)
    for z in (depth, refined):
        y, x = np.nonzero(z)
        assert len(x) > 1400
        assert frame.valid_mask[y, x].all()
        u = np.rint(x-16./z[y, x]).astype(int)
        assert frame.right_valid_mask[y, u].all()
        assert not z[60:130, 185:215].any()
    left[~frame.valid_mask] = 0
    right[~frame.right_valid_mask] = 255
    np.testing.assert_array_equal(stereo_depth(left, right, _K, _BASELINE, pad_search=pad, **masks), depth)
    np.testing.assert_array_equal(refine_map_depth(left, right, depth, 16., 4, **masks), refined)
    if not pad:
        np.testing.assert_array_equal(inspection._range(frame, "stereo", _BASELINE), depth)


def test_direct_registration_needs_unmasked_features_in_both_views_and_right_patch():
    f = _pair()
    hidden = np.zeros(_SHAPE, bool)
    for masks in (dict(old_valid_mask=hidden), dict(new_valid_mask=hidden),
                  dict(old_right_bgr=f.right_bgr, baseline_m=_BASELINE, old_right_valid_mask=hidden)):
        with pytest.raises(ValueError):
            rgbd_motion(f.bgr, f.depth_m, f.bgr, f.K, **masks)
    observed = f.bgr.copy()
    observed[~f.valid_mask] = [200, 0, 180]
    pose = rgbd_motion(f.bgr, f.depth_m, observed, f.K, old_valid_mask=f.valid_mask,
                       new_valid_mask=f.valid_mask)
    np.testing.assert_allclose(pose, np.eye(4), atol=1.e-6)
    # A silhouette in a textureless scene is not a scene feature.
    observed[f.valid_mask] = 20
    with pytest.raises(ValueError, match="no textured features"):
        rgbd_motion(observed, f.depth_m, observed, f.K, old_valid_mask=f.valid_mask)


@pytest.mark.parametrize("lidar", [False, True])
def test_visual_continuity_masks_projected_laser_and_depth_landmarks(lidar):
    f = _pair()
    points = unproject(f.depth_m, f.K, stride=6) if lidar else None
    sample = Sample(f, np.eye(4), None if lidar else f.depth_m, points)
    tracks = ImageTracks(sample, np.eye(4))
    x, y = tracks.pixels.astype(int).T
    assert len(x) > 24 and f.valid_mask[y, x].all()
    blocked = replace(f, seq=2, stamp=1.05, valid_mask=np.zeros(_SHAPE, bool))
    with pytest.raises(ValueError, match="lost visual support"):
        tracks.advance(blocked)
    with pytest.raises(ValueError):
        ImageTracks(replace(sample, frame=blocked), np.eye(4))


def test_derotated_recovery_rejects_a_hidden_anchor_or_target():
    f = _pair()
    visible = Sample(f, np.eye(4), f.depth_m, None)
    blocked = replace(visible, frame=replace(f, valid_mask=np.zeros(_SHAPE, bool)))
    for a, b in ((visible, blocked), (blocked, visible)):
        with pytest.raises(ValueError):
            derotated_motion(a, b, np.eye(4), baseline=None)


def test_inspection_discards_robot_depth_from_samples_votes_and_photo_roundtrip(tmp_path):
    f = _pair()
    depth = inspection._range(f, "rgbd", None)
    assert not depth[~f.valid_mask].any() and (f.depth_m == 2.).all()
    samples = inspection._Samples(.012)
    samples.add(f, depth, np.eye(4), 3.)
    xyz, *_ = samples.arrays()
    uvz = xyz @ f.K.T
    x, y = np.rint(uvz[:, :2]/uvz[:, 2:]).astype(int).T
    assert len(x) > 300 and f.valid_mask[y, x].all()
    points = unproject(f.depth_m, f.K, stride=10)
    votes = inspection._DepthVotes(points, .012)
    for _ in range(3):
        votes.observe(np.eye(4), f.K, depth)
    np.testing.assert_array_equal(votes.confirmed(), f.valid_mask[::10, ::10].ravel())
    inspection._save_photo(tmp_path/"1.png", f)
    inspection._save_photo(tmp_path/"2.png", replace(f, valid_mask=None))
    poses = [np.eye(4)] * 2
    first, second = inspection._photo_views(tmp_path, [1, 2], [f.K]*2, poses)
    np.testing.assert_array_equal(first[3], f.valid_mask)
    np.testing.assert_array_equal(first[0][f.valid_mask], f.bgr[f.valid_mask])
    assert (first[0][~f.valid_mask] == 127).all() and second[3] is None
    np.testing.assert_array_equal(second[0], f.bgr)


def test_robot_contrast_cannot_win_texture_view_selection():
    vertices = np.array([[-.35, -.35, 1.], [-.35, .35, 1.], [.35, .35, 1.]])
    faces = np.array([[0, 1, 2]])
    mask = np.ones(_SHAPE, bool)
    mask[:, :60] = False
    plain = np.full((*_SHAPE, 3), 60, np.uint8)
    # Give the first view a weak but genuine edge outside the test triangle.
    plain[:, -5:] = 80
    noisy = _pair().bgr
    noisy[mask] = 220
    atlas, _, seen = bake_texture(vertices, faces, [(plain, _K, np.eye(4), None),
                                                   (noisy, _K, np.eye(4), mask)])
    assert seen.all() and (atlas == 60).any() and np.isin(atlas, [60, 127]).all()


def test_inspection_uses_only_filtered_beams_and_matching_point_times(tmp_path):
    target = np.array([[0., 0., 1.]])
    xy = np.mgrid[-5:6, -5:6].reshape(2, -1).T * .008
    hits = np.column_stack((xy, np.ones(len(xy))))
    raw = np.vstack((hits, hits + [1., 0., 0.]))
    assert inspection.classify(target, np.zeros(3), raw)[0] == inspection.Sight.COVERED
    # Ineligible returns have offsets far outside the valid motion interval.
    # Both must be discarded before deskew and before checking the target.
    keep = raw[:, 0] > .5
    frames = [Observation(i, 1.+.1*i, lidar=raw, point_time_s=np.where(keep, 0., .6),
                          mask_model="fixture", lidar_valid=keep) for i in (0, 1)]
    meta = write_recording(tmp_path/"sensors", frames, source="sim", boot="boot",
                           calibration="fixture", baseline_m=None, T_BL=np.eye(4),
                           lidar_calibration="lidar")
    state = inspection._visibility(tmp_path/"sensors", meta, [0, 1], [1., 1.1],
                                   np.stack([np.eye(4)]*2), target, .04, cameras={}, local={})
    assert state.tolist() == [inspection.Sight.UNKNOWN]


@pytest.mark.parametrize("mask", [np.ones(_SHAPE, np.uint8), np.ones((20, 20), bool)])
def test_mask_shape_and_dtype_are_checked(mask):
    f = _pair()
    with pytest.raises(ValueError, match="pixel mask"):
        mask_depth(f.depth_m, mask)
    with pytest.raises(ValueError, match="pixel mask"):
        stereo_depth(f.bgr, f.right_bgr, f.K, _BASELINE, right_valid_mask=mask)


def test_replay_and_baking_exclude_robot_and_keep_heldout_denominator(tmp_path):
    sensors, result, output = tmp_path/"sensors", tmp_path/"map", tmp_path/"scene"
    k = np.array([[80., 0., 32.], [0., 80., 32.], [0., 0., 1.]])
    frames = []
    for i in range(3):
        # Only the final training view can see through the first view's gap.
        valid = np.ones((64, 64), bool)
        if i != 2:
            valid[18:40, 20:47] = False
        image = np.full((64, 64, 3), 180, np.uint8)
        image[~valid] = [255, 0, 255]
        depth = np.ones(valid.shape, np.float32)
        depth[~valid] = .2
        frames.append(Observation(i, 1.+i*.1, np.zeros(4), image, k, depth,
                                  valid_mask=valid, mask_model="fixture"))
    meta = write_recording(sensors, frames, source="sim", boot="boot", calibration="fixture",
                           baseline_m=None, T_BL=None)
    report = replay(sensors, result, _Wrist(), "fixed")
    assert report["sensor_digest"] == meta["sha256"]
    with np.load(result/"estimate.npz") as data:
        assert len(data["points"]) > 50 and (data["points"][:, 2] == 1.).all()
    baked = reconstruct(sensors, result, output, world_from_map=np.eye(4), hold_out=2)
    assert baked["baked_seq"] == [0, 2]
    stats = baked["heldout"]
    assert stats["pixels"] == 64*64 and 0 < stats["compared"] <= frames[1].valid_mask.sum()
    assert stats["mae_bgr"] == 0.
    atlas = cv2.imread(str(output/"bundle/visual/atlas_000.png"))
    assert (atlas == 180).any() and np.isin(atlas, [127, 180]).all()
    after, stream = read_recording(sensors)
    assert after == meta
    for original, saved in zip(frames, stream, strict=True):
        np.testing.assert_array_equal(saved.bgr, original.bgr)
        np.testing.assert_array_equal(saved.depth_m, original.depth_m)
