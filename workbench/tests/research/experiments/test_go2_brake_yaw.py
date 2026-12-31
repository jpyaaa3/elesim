import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_brake_yaw as yaw
from workbench.research.experiments.go2_compound_regression import _turns


@pytest.mark.parametrize('phase',range(24))
def test_same_physical_phase_as_official_score(phase):
    angle = np.sin(np.arange(221)*.015)+np.cos(np.arange(221)*.01)
    b = yaw.boundaries(angle,phase,np.ones((221,4))*20.)
    assert b['first_boundary_ms']==20*((-phase)%24)
    assert abs(b[f"net{b['peak_window']}_deg"])==pytest.approx(_turns(angle,phase)[0])
    assert (b['b0_rate_deg_s'] is None)==(phase==0)


def test_fixed_ends_bound_and_exact_contacts():
    a = np.interp(np.arange(221),[36,84,132,180],[-.75,.2,.67,.64])
    loads = np.ones((221,4))*50.
    loads[36:39] = 1.
    loads[40:46,:3] = 1.
    loads[84] = 0
    b = yaw.boundaries(a,6,loads)
    assert b['no_support_ms']==30
    assert b['single_support_ms']==60
    assert b['supporters_b1']==0
    assert b['fixed_02_min_max_deg']==pytest.approx(.71)
    assert b['fixed_triple_min_max_deg']==pytest.approx(.71)
    assert b['net2_deg']==pytest.approx(.47)
    with pytest.raises(ValueError):
        yaw.boundaries(a[:132],6,loads)


def test_identical_torque_or_interrupted_goal_not_fixed_pose():
    w = np.zeros((20,19))
    stand = np.arange(12,dtype=float)
    w[:,7:] = stand
    assert yaw.fixed_target_start(w,stand) is None
    w[:,1] = 1.
    w[8,13] += 1.e-8
    assert yaw.fixed_target_start(w,stand)==9
    w[-1,1] = 0.
    assert yaw.fixed_target_start(w,stand) is None


def test_world_translation_and_wrap_leave_twist_unchanged():
    q = np.zeros((221,4,3))
    # The foot sphere center is 2 mm behind its link in the calf frame.
    ref = yaw.sole_centers(q)[0]
    np.testing.assert_allclose(ref[0],[.1914,.142,-.426])
    rows = np.zeros((221,59))
    rows[:,1:4] = [3.,-11.,.426]
    a = np.linspace(179.,181.,221)
    rows[:,6] = (a+180.)%360.-180.
    rows[:,10:14] = 15.
    rows[83,12] = 1.
    rows[100,11] = 0.
    feet = ref@Rotation.from_euler('z',a,degrees=True).as_matrix().transpose(0,2,1)
    rows[:,44:56] = (feet+rows[:,None,1:4]).reshape(-1,12)
    z = dict(r_heading=np.deg2rad(179.),r_ref_feet=ref,r_ref_rpy=np.zeros(3),stand=np.zeros(12))
    writes = np.zeros((220,19))
    writes[90:,1] = 1.
    writes[101,9] = .005
    angles = yaw._motion(rows,z['r_heading'])[1]
    measured = yaw.placement(z,rows,angles,writes)
    assert measured['last_land_ms']==1010
    assert measured['fixed_ms']==1020
    assert measured['end_deg']==pytest.approx(2.)
    assert abs(measured['gap_land_deg'])<1.e-10
    assert abs(measured['target_twist_land_deg'])>0.
    assert measured['fk_error_mm']<1.e-10
    rows[112,44] += .001
    with pytest.raises(ValueError,match='centers'):
        yaw.placement(z,rows,angles,writes)
    rows[-1,11] = 1.
    assert 'last_land_ms' not in yaw.placement(z,rows,angles,writes)


def test_aborted_runs_do_not_generate_apparent_low_yaw(monkeypatch):
    monkeypatch.setattr(yaw,'check_trace',lambda *args: None)
    monkeypatch.setattr(yaw,'inspect',lambda p: {'completed':False,'fault':'aborted'})
    assert yaw.analyze(None,None,None)==dict(status='aborted',fault='aborted',brake_pass=False)
