"""Validate that the video reader keeps recorded coordinates and physical time."""
import hashlib
import json

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter.video import Replay, URDF, overview


def fixture(tmp_path):
    trace, report = tmp_path/'trace.npz', tmp_path/'report.json'
    poses = np.zeros((2, 3, 2, 7))
    poses[..., 3] = 1.
    poses[0, 1, 0, 3:] = [.5**.5, .5**.5, 0., 0.]
    poses[0, 1, 0, :3] = [1., 2., 3.]
    obj = np.zeros((2, 3, 7))
    obj[..., 3] = 1.
    obj[0, 1, 2] = .67
    np.savez(trace, ticks=[0, 4, 8], dt_s=.01, valid=[[True, True, False], [True, True, True]],
             links=['base', 'wedge'], poses=poses, object_pose=obj, diameter_mm=125.,
             hold_s=np.zeros((2, 3)), touch=np.zeros((2, 3, 2)), clearance_m=np.zeros((2, 3)))
    row = dict(index=0, tick=4, final_xyz_m=[0., 0., .67], reason='physical_fault', success=False)
    info = dict(schema='hug-diameter-replay-v1', height_m=1.1, diameter_mm=125., dt_s=.01, free=False,
                urdf_sha256=hashlib.sha256(URDF.read_bytes()).hexdigest(), rows=[row, {}])
    report.write_text(json.dumps(info))
    return trace, report, info


def test_video_preserves_wxyz_poses_and_terminal_tick(tmp_path):
    trace, report, _ = fixture(tmp_path)
    r = Replay.load(trace, report, 0)
    assert r.diameter == 125
    assert r.ticks.tolist() == [0, 4]
    assert 4*r.dt == .04
    point = r.transforms[1, 0] @ [0., 1., 0., 1.]
    np.testing.assert_allclose(point, [1., 2., 4., 1.])
    assert r.transforms[1, -1, 2, 3] == .67
    view, span = overview(r)
    np.testing.assert_allclose(view[:3, :3] @ view[:3, :3].T, np.eye(3), atol=1e-9)
    assert span > 1.1


@pytest.mark.parametrize('mismatch', ['tick', 'diameter', 'urdf', 'position', 'lane', 'hold'])
def test_video_rejects_mismatched_report(tmp_path, mismatch):
    trace, report, info = fixture(tmp_path)
    row = info['rows'][0]
    if mismatch == 'tick':
        row['tick'] = 8
    elif mismatch == 'diameter':
        info['diameter_mm'] = 100.
    elif mismatch == 'urdf':
        info['urdf_sha256'] = 'wrong'
    elif mismatch == 'position':
        row['final_xyz_m'][0] = .3
    elif mismatch == 'hold':
        row.update(reason='success', success=True, hold_s=5.)
    report.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        Replay.load(trace, report, -1 if mismatch == 'lane' else 0)
