"""Same depth seeds, changing RGB evidence only. No sensor motion commands.

python3 -m workbench.research.experiments.slam.guidance OUTPUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist, inverse
from elesim_pilot.slam.guidance import project_ranges, propose
from workbench.research.analysis.slam_guidance_score import score
from .pipe import _K, _SHAPE, _duct, arm_q_at
from .room import pose


def duct_inputs(data, seed):
    scene = _duct(seed)
    plate = pose((.315, 0., .087))
    wrist = Wrist(data / 'models/arm/default.json',
                  data / 'calibration/cameras/zed_mini.hand_eye.json', plate)
    lidar = pose((.28945, 0., -.046825), (0., 2.8782, 0.))
    camera = wrist(arm_q_at(0., straight=True))
    rng = np.random.default_rng(seed)
    # Translation is used by the renderer only. Projection receives an
    # extrinsic computed from the wrist and LiDAR mounts, never a world pose.
    for label, translation in [('entrance', -.52), ('inside', 0.)]:
        base = pose((translation, 0., 0.))
        image, truth = scene.camera(base @ camera, _K, _SHAPE)
        raw = scene.lidar(base @ lidar)
        for kind in ('full', 'sparse'):
            cloud = raw
            if kind == 'sparse':
                cloud = raw[rng.random(len(raw)) < .30]
                ranges = np.linalg.norm(cloud, axis=1, keepdims=True)
                cloud = cloud*(1 + rng.normal(0., .018, size=ranges.shape)/ranges)
            sparse = project_ranges(cloud, inverse(camera) @ lidar, _K, _SHAPE)
            yield label+'-lidar-'+kind, image, sparse, truth
        # Independent same-view control. Select 1% of the analytical ZED
        # samples. A disabled depth channel cannot use this control.
        z = np.where((truth >= .12) & (truth <= 4.) & (rng.random(_SHAPE) < .01), truth, 0.)
        yield label+'-wrist-one-percent', image, z, truth


def edge_controls():
    # Occluded slot and a contrasting painted stripe give the same image.
    # Nothing samples the middle of either stripe, so RGB cannot disambiguate.
    y, x = np.indices(_SHAPE)
    stripe = (x >= 155) & (x < 165)
    depth = np.ones(_SHAPE, np.float32)
    sparse = np.where((x % 16 == 8) & (y % 16 == 8), depth, 0.)
    assert not sparse[stripe].any()
    image = np.full((*_SHAPE, 3), 165, np.uint8)
    image[stripe] = (28, 30, 50)
    hole = depth.copy()
    hole[stripe] = 1.5
    yield 'slot', image, sparse, hole
    yield 'paint', image, sparse, depth
    yield 'same-color-slot', np.full_like(image, 165), sparse, hole


def experiment(root, *, data=Path('payload/data'), seed=17):
    root.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    results = {}
    for cases in (duct_inputs(data, seed), edge_controls()):
        for name, image, sparse, truth in cases:
            item = dict(seeds=int(np.count_nonzero(sparse)), trials={},
                        input_sha256=hashlib.sha256(image.tobytes()+sparse.tobytes()).hexdigest())
            results[name] = item
            arrays = dict(bgr=image, sparse=sparse, truth=truth)
            for method, radius, use_rgb in [('short', 16., False), ('wide', 36., False),
                                            ('guided', 36., True)]:
                start = perf_counter()
                layer = propose(image, sparse, span_px=radius, guided=use_rgb)
                elapsed = perf_counter()-start
                # Combine only for scoring. The on-disk arrays stay disjoint.
                assert not np.any((layer.inferred_m > 0) & (sparse > 0))
                combined = sparse+layer.inferred_m
                result = score(truth, sparse, combined, near=.12, far=4.)
                result.update(seconds=elapsed, span_px=radius, use_rgb=use_rgb,
                              patches=int(layer.patches.max()))
                item['trials'][method] = result
                arrays[method] = layer.inferred_m
                if use_rgb:
                    arrays.update(boundaries=layer.boundaries, patches=layer.patches)
            np.savez_compressed(root/(name+'.npz'), **arrays)
    report = dict(seed=seed, shape=_SHAPE, K=_K.tolist(), cases=results,
                  purpose='offline development only, proposed depth excluded from SLAM and collision',
                  source='synthetic duct, nominal projection, zero timing error, no robot occlusion',
                  sparse_lidar='30% retained independently, radial sigma 18 mm')
    (root/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--data', type=Path, default=Path('payload/data'))
    parser.add_argument('--seed', type=int, default=17)
    experiment(**vars(parser.parse_args()))
