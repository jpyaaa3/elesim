"""Cross-check both solved pose sources against their plans, clocks and verdicts."""
import json

import numpy as np
import pytest

from elesim_sim.simulation.hold_evaluation import SETTINGS
from workbench.research.experiments.hug_diameter import wide_video as v
from workbench.research.experiments.hug_diameter.geometry import MANIFEST


def fixture(root, dense=False, mismatch=None):
    key = 'video-125'
    source = root / 'in' / (key+'.npz')
    report = root / 'out' / (key+'.json')
    source.parent.mkdir()
    report.parent.mkdir()
    commands = np.zeros((2, 2001, 4))
    xy = [[10., 11.], [12., 13.]]
    np.savez(source, diameter_mm=125., commands=commands, xy_mm=xy, measured_xy_mm=xy)
    plans = [dict(lane=i, diameter_mm=125., point=i+1, method='sample', split='development', xy_mm=p)
             for i, p in enumerate(xy)]
    v.save(source.with_suffix('.json'), dict(diameter_mm=125., input_sha256=v.digest(source), rows=plans))
    results = []
    for i, (k, point) in enumerate(zip((5, 503), xy)):
        results.append(dict(index=i, tick=k, diameter_mm=125., xy_mm=point, measured_xy_mm=point,
                            duration_s=(k+1)*.01, success=bool(i), reason='success' if i else 'physical_fault',
                            grasp=bool(i), lift=bool(i), clearance_mm=80., slip_mm=2., contact_fraction=1.,
                            final_xyz_m=[k/1000., 0., 0.], final_quat_wxyz=[1., 0., 0., 0.],
                            hold_start_tick=4 if i else None, hold_s=float(5*i), grasp_tick=4 if i else None,
                            terminal_q=[0.]*12, tracking_fault=[False]*4, joint_fault=False,
                            fault_links=None if i else ['housing', 'cylinder']))
    radius = .0625
    lateral = .3*(3*radius**2 + 1.1**2)/12
    info = dict(diameter_mm=125., settings=SETTINGS, input_sha256=v.digest(source),
                inertia_kg_m2=np.diag([lateral, lateral, .15*radius**2]).tolist(),
                urdf_sha256=v.digest(v.video.URDF), policy_sha256=v.digest(v.POLICY / 'manifest.json'),
                seed=71, free=False, legacy_mass=False, mass_kg=.3, rows=results)
    ticks = np.arange(0, 504, 1 if dense else 4)
    poses = np.zeros((2, len(ticks), 1, 7))
    poses[..., 3] = 1.
    samples = np.zeros((2, len(ticks), 22))
    samples[..., 3] = 1.
    samples[..., 0] = ticks*.001
    samples[1, :, 14] = (ticks-3).clip(min=0)
    if mismatch == 'clock':
        ticks[1] += 1
    elif mismatch == 'command':
        commands[0, 4, 1] += .2
    elif mismatch == 'hold':
        samples[1, -1, 14] -= 1
    elif mismatch == 'late_grasp':
        results[1]['grasp_tick'] = 7
    elif mismatch == 'assembly':
        info['urdf_sha256'] = 'other'
    trace = dict(links=['base'], ticks=ticks, poses=poses, commands=commands[:, ticks])
    if dense:
        trace.update(samples=samples, last_ticks=[5, 503])
    else:
        info.update(schema='hug-diameter-replay-v1', height_m=1.1, dt_s=.01, substeps=4,
                    genesis_version=MANIFEST['required_physics']['genesis_version'])
        trace.update(valid=ticks[None, :] <= np.array([[5], [503]]), object_pose=samples[..., :7],
                     touch=samples[..., 8:10], hold_s=samples[..., 14]*.01, clearance_m=samples[..., 13],
                     dt_s=.01, diameter_mm=125.)
    v.save(report, info)
    np.savez(report.with_suffix('.npz'), **trace)
    return key


@pytest.mark.parametrize('dense', [True, False])
def test_preserves_recorded_frames_and_verdict_time(tmp_path, dense):
    key = fixture(tmp_path, dense)
    (short, failure), (long, success) = v.cases(tmp_path, key)
    assert short.ticks.tolist() == [0, 4]
    assert failure['frames'] == 2 and failure['terminal_offset_s'] == .01
    assert 'housing + cylinder' in v.verdict(failure)
    assert success['frames'] == 126 and success['fps'] == 25
    assert success['terminal_offset_s'] == .03 and success['reason'] == 'success'
    assert long.ticks[-1] == 500 and long.hold[-1] == pytest.approx(4.97)
    assert long.transforms[-1, -1, 0, 3] == .5
    assert success['result']['final_xyz_m'][0] == .503
    assert 'Held 5.00 s' in v.verdict(success)


@pytest.mark.parametrize('dense', [True, False])
@pytest.mark.parametrize('mismatch', ['command', 'clock', 'hold', 'assembly'])
def test_rejects_misaligned_media(tmp_path, dense, mismatch):
    key = fixture(tmp_path, dense, mismatch)
    with pytest.raises(ValueError):
        list(v.cases(tmp_path, key))


def test_labels_follow_strict_verdict(tmp_path):
    key = fixture(tmp_path, mismatch='late_grasp')
    _, meta = next(v.cases(tmp_path, key, 1))
    assert meta['result']['success'] and not meta['success']
    assert 'Under 5 s' in v.verdict(meta)
