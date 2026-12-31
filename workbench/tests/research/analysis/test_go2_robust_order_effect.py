import numpy as np

from workbench.research.analysis.go2_robust_order_effect import nearest_offset


def test_common_shift_with_one_or_two_limiting_feet():
    assert nearest_offset([[10.,0.]]*4)==[0.,0.]
    np.testing.assert_allclose(nearest_offset([[12.,0.]]*4), [2.,0.])
    np.testing.assert_allclose(nearest_offset([[10.,6.],[10.,-6.],[0.,0.],[0.,0.]]), [2.,0.])
    np.testing.assert_allclose(nearest_offset([[11.,0.],[-9.,0.]]*2), [1.,0.])


def test_no_translation_for_distorted_feet():
    assert nearest_offset([[11.,0.],[-10.,0.]]*2) is None
    # Pairwise overlap alone does not establish a common point.
    assert nearest_offset([[0.,11.],[9.5,-5.5],[-9.5,-5.5],[0.,0.]]) is None


def test_first_swing_uses_physical_contact_and_body_frame():
    from workbench.research.analysis.go2_robust_order_effect import front_transfer
    rows=np.zeros((6,59))
    rows[:,6]=90
    rows[:,44]=-.1
    rows[:,47]=.1
    rows[:2,11]=10
    rows[3,49]=.02
    rows[5,11]=50
    phases=np.array(['decel','decel','transfer','place_FR','place_FR','settle'])
    result=front_transfer(rows,phases,dict(feet=np.zeros((4,3))))
    assert result['last_load']==1 and result['start']==3 and result['stop']==5
    assert result['lift_mm']==20 and result['peak_load_N']==50
    assert np.isclose(result['width_error_mm']['3'],200)
