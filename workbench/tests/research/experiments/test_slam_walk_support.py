from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation
from workbench.research.experiments.slam.walk_support import paired_frames


def _frame(i):
    rng = np.random.default_rng(i)
    return Observation(i, 1. + i, lidar=rng.uniform(.1, 2., (1000, 3)).astype('f4'),
                       lidar_valid=np.arange(1000) % 3 == i, mask_model="mask",
                       bgr=np.zeros((4, 4, 3), np.uint8), q=np.zeros(4))


def test_walk_control_repeats_first_cloud_and_mask_only():
    frames = [_frame(0), _frame(1)]
    for moving in (False, True):
        counts = Counter()
        output = list(paired_frames(frames, moving=moving, sparse=False, counts=counts, seed=1))
        assert counts["frames"] == 2
        for i, sample in enumerate(output):
            source = frames[i if moving else 0]
            assert sample.bgr is None and sample.q is None
            assert (sample.seq, sample.stamp) == (i, 1. + i)
            np.testing.assert_array_equal(sample.lidar, source.lidar)
            np.testing.assert_array_equal(sample.lidar_valid, source.lidar_valid)


def test_sparse_walk_keeps_return_mask_and_reuses_seed():
    from scipy.spatial import cKDTree

    def unit(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    source = [_frame(0), _frame(1)]
    controls = []
    for moving in (False, True):
        out = list(paired_frames(source, moving=moving, sparse=True, counts=Counter(), seed=1701))
        controls.append(out[0])
        for i, frame in enumerate(out):
            original = source[i if moving else 0]
            error, nearest = cKDTree(unit(original.lidar)).query(unit(frame.lidar))
            assert 0 < len(frame.lidar) < len(original.lidar) and error.max() < 1.e-5
            np.testing.assert_array_equal(frame.lidar_valid, original.lidar_valid[nearest])
    np.testing.assert_array_equal(controls[0].lidar, controls[1].lidar)


def test_refuse_timed_scan():
    frame = replace(_frame(0), point_time_s=np.zeros(1000))
    with pytest.raises(ValueError, match="simultaneous"):
        list(paired_frames([frame], moving=False, sparse=True, counts=Counter(), seed=1))
