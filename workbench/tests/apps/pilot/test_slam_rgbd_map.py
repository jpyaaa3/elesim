"""RGB-D final-map sampling keeps measured pixel/depth pairs and ray origins."""
import numpy as np
import pytest

from elesim_pilot.slam import replay
from elesim_pilot.slam.preview import Preview
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.tracker import Tracker


class Wrist:
    digest = "example"

    def __call__(self, q):
        eye = np.eye(4)
        eye[:3, 3] = [.31, -.04, .26]
        return eye


def test_smooth_patch_selects_real_upper_median_and_never_moves_it():
    depth = (1. + np.arange(16, dtype=np.float32)/1000).reshape(4, 4)
    depth[0, 0] = 0.
    depth[0, 1] = 10.01
    depth[0, 2] = .119
    depth[0, 3] = np.nan
    chosen = replay._rgbd_map_depth(depth, 0)
    assert np.count_nonzero(chosen) == 1
    assert chosen[2, 2] == depth[2, 2]
    assert not np.shares_memory(chosen, depth)
    assert not replay._rgbd_map_depth(np.zeros_like(depth), 0).any()


def test_step_edge_and_sparse_block_keep_their_stride_witness():
    depth = np.ones((4, 12), np.float32)
    depth[0, 0] = .78  # A foreground much thinner than the output spacing.
    depth[2:, 4:8] = 0.
    depth[:2, 4:8] += np.arange(8, dtype=np.float32).reshape(2, 4)*.001
    depth[0, 8] = 0.
    depth[2:, 8:] = .65
    chosen = replay._rgbd_map_depth(depth, 0)
    expected = np.zeros_like(depth)
    expected[0, :8:4] = depth[0, :8:4]
    np.testing.assert_array_equal(chosen, expected)


def test_padded_edges_do_not_wrap_and_shifted_blocks_cover_between_grid_lines():
    depth = np.ones((13, 17), np.float32)
    depth[5:8, 7:12] = 0.
    samples = [replay._rgbd_map_depth(depth, i) for i in range(16)]
    assert all(s.shape == depth.shape and not s[depth == 0.].any() for s in samples)
    np.testing.assert_array_equal(samples[0], replay._rgbd_map_depth(depth, 16))
    np.testing.assert_array_equal(np.maximum.reduce(samples), depth)


def test_range_tail_reduction_does_not_fill_invalid_rays():
    rng = np.random.default_rng(41)
    depth = rng.normal(3., .01, (120, 160)).astype(np.float32)
    depth[rng.random(depth.shape) < .08] = 0.
    chosen = replay._rgbd_map_depth(depth, 0)
    original = depth[::4, ::4]
    assert np.count_nonzero(chosen) >= .9*np.count_nonzero(original)
    np.testing.assert_array_equal(chosen[chosen > 0], depth[chosen > 0])
    assert np.percentile(abs(chosen[chosen > 0]-3.), 95) < .6*np.percentile(
        abs(original[original > 0]-3.), 95)


@pytest.mark.parametrize("mode", ["rgbd", "fixed"])
def test_only_final_rgbd_map_selects_actual_unmasked_pixels(tmp_path, mode, monkeypatch):
    y, x = np.indices((17, 21))
    image = np.stack([x, y, x+y], axis=-1).astype(np.uint8)
    k = np.array([[53., 0., 10.], [0., 51., 8.], [0., 0., 1.]])
    visible = (x < 8) | (x > 12)
    depth = (1.+(x % 4+4*(y % 4))*.001).astype(np.float32)
    depth[~visible] = .20
    image[~visible] = [255, 0, 255]
    depth[:4, :4] = 0.
    frame = Observation(11, 1., np.zeros(4), image, k, depth, valid_mask=visible, mask_model="model")
    sensors = tmp_path/"sensors"
    meta = write_recording(sensors, [frame], source="sim", boot="one", calibration=Wrist.digest,
                           baseline_m=None, T_BL=None)
    tracker = Tracker(Wrist(), meta, mode)
    calls = []
    sample = replay._rgbd_map_depth

    def checked(values, index):
        assert not values[~visible].any()
        calls.append(index)
        return sample(values, index)

    monkeypatch.setattr(replay, "_rgbd_map_depth", checked)
    assert tracker.push(frame) is not None
    assert Preview().update(tracker)["points"] and not calls
    result = tmp_path/"map"
    replay.save_result(tracker, sensors, result, meta, voxel=.001)
    assert calls == ([0] if mode == "rgbd" else [])
    with np.load(result/"estimate.npz") as estimate, np.load(result/"rays.npz") as rays:
        points = estimate["points"]
        origin = rays["origins"]
    np.testing.assert_allclose(origin, np.broadcast_to([.31, -.04, .26], points.shape))
    u, v, z = ((points-origin) @ k.T).T
    col, row = np.rint(u/z).astype(int), np.rint(v/z).astype(int)
    assert len(points) > 10 and visible[row, col].all()
    assert np.all(image[row, col, 0] == col) and np.all(image[row, col, 1] == row)
    np.testing.assert_allclose(z, depth[row, col])
    assert np.all(z > .2)
    assert bool(np.any(row % 4)) == (mode == "rgbd")
    assert not tracker.last.depth[~visible].any()
    after, stream = read_recording(sensors)
    assert after == meta
    saved, = stream
    np.testing.assert_array_equal(saved.bgr, image)
    np.testing.assert_array_equal(saved.depth_m, depth)
