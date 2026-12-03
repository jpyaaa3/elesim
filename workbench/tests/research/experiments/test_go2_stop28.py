import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
    from go2_stop28 import REF, braking_profile, foot_offsets, leg_angles, rear_brake_forces, score


def test_leg_inverse_preserves_nominal_targets():
    q=REF.reshape(4,3)+np.array([[.04,-.11,.1],[-.02,.12,-.15],[.05,.07,-.12],[.03,-.09,.08]])
    np.testing.assert_allclose(leg_angles(foot_offsets(q)),q,atol=1.e-12)


def test_one_late_liftoff_prevents_one_second_hold():
    for phase in range(24):
        body=np.zeros((221,1,10))
        body[:,:,2]=.32
        body[:,:,3]=1.
        d=dict(command_phase=[phase],body=body,heading=[0.],origin=np.zeros((1,2)),speed=[0.],
               loads=np.full((221,1,4),25.),feet=np.zeros((221,1,4,3)),knee=np.full((221,1),.16),
               impact=np.zeros((221,1)),points=np.zeros((221,1)),handoff=[48],source=[1],idle=[78])
        assert score('ramp',d)[0]['passed']
        d['loads'][:121,0,0]=0.
        assert not score('ramp',d)[0]['passed']

def test_shortened_ramp_preserves_physical_stop_point_and_brakes_smoothly():
    durations=np.array([.60,.72,.84,.96])
    speeds=np.array([.65,.75,.80,.93])
    for age in (0,48,110):
        _,weight,rate,travel=braking_profile(age,speeds,durations)
        np.testing.assert_allclose(weight,1. if age==0 else 0.,atol=1e-12)
        np.testing.assert_allclose(rate,0.,atol=1e-12)
        np.testing.assert_allclose(travel,0. if age==0 else .48*speeds,atol=1e-12)
    age=15.
    _,weight,rate,travel=braking_profile(age,speeds,durations)
    later=braking_profile(age+.00001,speeds,durations)
    np.testing.assert_allclose((later[3]-travel)/(.00001*.02),speeds*weight,rtol=2e-6)
    np.testing.assert_allclose((later[1]-weight)/(.00001*.02),rate,rtol=2e-6)


def test_brake_transfer_conserves_force_and_moment_on_diagonal_support():
    rx=np.array([[.20,.20,-.20,-.20]])
    ry=np.array([[.13,-.13,.13,-.13]])
    for load in ([90.,0.,0.,85.],[0.,90.,85.,0.],[90.,90.,0.,0.]):
        normal=np.array([load])
        dx,dy=rear_brake_forces(normal,rx,ry,1.,.12,0.)
        np.testing.assert_allclose([dx.sum(),dy.sum(),(rx*dy-ry*dx).sum()],0,atol=1e-10)
        assert np.all(dx[normal==0]==0) and np.all(dy[normal==0]==0)
        if sum(load[2:]):
            assert dx[0,2:].sum()>0

    # The body receives the opposite of the actuator-side yaw moment.
    normal=np.array([[60.,60.,60.,60.]])
    dx,dy=rear_brake_forces(normal,rx,ry,1.,.12,1.5)
    np.testing.assert_allclose((rx*dy-ry*dx).sum(),1.5)
    dx,dy=rear_brake_forces(normal,rx,ry,0.,.12,1.5)
    np.testing.assert_array_equal(dx,0.)
    np.testing.assert_array_equal(dy,0.)
