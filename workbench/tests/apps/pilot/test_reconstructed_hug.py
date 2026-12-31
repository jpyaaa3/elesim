"""Reconstruction -> solver -> three-anchor command interpolation contracts."""
import hashlib
from pathlib import Path
import shutil
import numpy as np
import pytest
from elesim_pilot.reconstruction.hug import HugModel, fit_cylinder

ROOT=Path(__file__).resolve().parents[4]
MODEL=ROOT/'payload/data/policies/hug-d100'


def cloud(center=(.42,.11,.55),diameter=.1):
    a=np.linspace(0,2*np.pi,96,endpoint=False)
    return np.array([[center[0]+diameter/2*np.cos(t),center[1]+diameter/2*np.sin(t),z]
                     for z in np.linspace(0,1.1,20) for t in a])


@pytest.mark.parametrize("center", [(.42, .11, .55), (100., -500., .55)])
def test_fits_geometry_not_mock_pose(center):
    fit=fit_cylinder(cloud(center=center))
    assert fit['center_world_m'] == pytest.approx(center, abs=1e-10)
    assert fit['diameter_mm']==pytest.approx(100)
    assert fit['residual_m']<1e-10


@pytest.mark.parametrize('diameter',[.045,.1025,.205])
def test_wrong_diameter_is_not_rounded_to_supported_model(diameter):
    with pytest.raises(ValueError, match='not a supported 50–200 mm cylinder'):
        fit_cylinder(cloud(diameter=diameter))


def test_rejects_box_and_nonfinite():
    p=cloud();p[:,0]=np.where(p[:,0]>.42,.47,.37)
    with pytest.raises(ValueError, match="not a supported 50–200 mm cylinder"):
        fit_cylinder(p)
    invalid = cloud()
    invalid[0] = np.nan
    with pytest.raises(ValueError, match="finite reconstructed vertices"):
        fit_cylinder(invalid)


@pytest.mark.skipif(not shutil.which('node'),reason='Node solver unavailable')
def test_exact_anchor_inverse_and_full_hold_budget():
    m=HugModel(MODEL)
    for i,c in enumerate(m.meta['anchors']):
        path,result=m.resolve(c['xy_mm'])
        assert path.shape==(2001,4)
        assert np.allclose(result['weights'],np.eye(3)[i],atol=1e-9)
        assert np.allclose(path[:m.paths.shape[1]],m.paths[i],atol=1e-9)
        hold = path[m.paths.shape[1]:]
        assert len(hold) * m.meta['dt_s'] >= 5.
        np.testing.assert_allclose(hold, np.broadcast_to(m.paths[i,-1], hold.shape), atol=1e-8)
        assert result['physical_success_verified'] is False
    with pytest.raises(ValueError, match='outside the supported'):
        m.resolve([300,300])


def test_changed_model_is_rejected(tmp_path):
    shutil.copytree(MODEL,tmp_path/'m')
    with (tmp_path/'m/kernel.js').open('a') as f:f.write('// changed')
    with pytest.raises(ValueError,match='checksum'):HugModel(tmp_path/'m')


def test_underslung_hug_rejects_upper_camera_even_with_original_dynamics():
    assets = ROOT / 'payload/data/models'
    model = HugModel(MODEL)
    with pytest.raises(ValueError, match='does not match'):
        model.validate_robot(assets / 'planning/zed-mini/arm.urdf')
    physics = assets / 'assemblies/zed-mini/robot.physics.urdf'
    with pytest.raises(ValueError, match='model_sha256'):
        model.validate_physics(dict(model.meta['required_physics'], mirroring=False,
                                model_sha256=hashlib.sha256(physics.read_bytes()).hexdigest()))


def test_physics_contract_rejects_kinematic_or_mirroring_sim():
    import copy
    model=HugModel(MODEL)
    profile=copy.deepcopy(model.meta['required_physics']);profile['mirroring']=False
    model.validate_physics(profile)
    for replacement in ({'arm_control_mode':'kinematic'},{'substeps':2},{'mirroring':True}):
        reason = 'source-matched' if 'mirroring' in replacement else 'physics differ'
        with pytest.raises(ValueError, match=reason):
            model.validate_physics(dict(profile, **replacement))
    with pytest.raises(ValueError, match=r'(?=.*gains)(?=.*command_slew_per_s)'):
        model.validate_physics(dict(profile, gains={"model": "xm540_mode5_12v_v1"},
                                    command_slew_per_s=[.05, 1., .3, .3]))
    changed=copy.deepcopy(profile)
    changed['urdf_options']['decompose_robot_error_threshold']=float('inf')
    with pytest.raises(ValueError, match='physics differ'):
        model.validate_physics(changed)


def test_ideal_hug_checks_physics_and_mirroring_with_servo_gains():
    model = HugModel(MODEL)
    profile = dict(model.meta['required_physics'], arm_control_mode='ideal', mirroring=False)
    model.validate_physics(profile)
    for replacement in ({'mirroring': True}, {'model_sha256': 'other'}, {'gains': {}}):
        reason = 'source-matched' if 'mirroring' in replacement else 'physics differ'
        with pytest.raises(ValueError, match=reason):
            model.validate_physics(dict(profile, **replacement))


def test_d100_anchors_fit_calibrated_travel_and_declared_playback_rates():
    from elesim_protocol.messages import SimMappingConfig, SimQ, sim_q_to_control_u

    model = HugModel(MODEL)
    limits = np.array(model.meta['required_physics']['command_slew_per_s'])
    mapping = SimMappingConfig()
    for path in model.paths:
        assert sim_q_to_control_u(SimQ(*path[0]), mapping).u_linear == pytest.approx(240.)
        assert path[-1, 0] == pytest.approx(0.)
        assert np.abs(np.diff(path[:, 0])).sum() == pytest.approx(.120)
        assert np.all(np.abs(np.diff(path, axis=0)) <= limits * model.meta['dt_s'] + 1e-12)
        assert (len(path) - 1) * model.meta['dt_s'] + 5 <= model.meta['episode_s']


def test_stationary_target_drift_and_diameter_layers():
    from elesim_pilot.reconstruction.hug import check_stationary_capture, policy_diameter
    for d in range(50,201,5):
        assert policy_diameter(fit_cylinder(cloud(diameter=d/1000))['diameter_mm'])==d
    assert all(policy_diameter(d) is None for d in (49.9,102.1,102.5,200.1,float('nan')))
    frame=np.eye(4)
    frame[0,3]=.0009
    check_stationary_capture(np.eye(4),frame,[.2,.1,.55])
    frame[0,3]=.0011
    with pytest.raises(RuntimeError,match='drift'):
        check_stationary_capture(np.eye(4),frame,[.2,.1,.55])
