from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.support.go2_gen2_deadline_front_damping import FrontDamping, damping


def sample(yaw=0.):
    rot = Rotation.from_euler("z", [yaw])
    position = np.array([[.7, -.1, .33]])
    feet = rot.apply([[.18, .14, -.31], [.17, -.12, -.31],
                      [-.18, .13, -.31], [-.19, -.13, -.31]]) + position
    return SimpleNamespace(pos=position, rot=rot.inv(), feet=feet[None],
        loads=np.array([[80., 90., 30., 35.]]), q=np.repeat([[0., .75, -1.5]], 4, 1),
        world_velocity=np.zeros((1, 3)), rpy=np.array([[0., 0., yaw]]),
        omega=np.zeros((1, 3)))


def test_dissipation_sign_and_roll():
    for yaw in [0., .7, -1.8]:
        s = sample(yaw)
        s.omega[0, 1] = .6
        offset = s.rot.inv().apply([.04, -.02, 0.])[0]
        force, speed = damping(s, offset[:2])
        reaction = -force
        moment = np.cross(s.feet[0]-s.pos[0]-offset, reaction).sum(0)
        assert speed < 0 and (reaction[:2, 2] > 0).all()
        assert not force[2:].any() and not force[:, :2].any()
        assert np.all(reaction[:, 2] <= .12*(s.loads[0]-5)+1.e-10)
        roll, pitch, _ = s.rot.apply(moment)[0]
        assert abs(roll) < 1.e-12 and pitch < 0
        s.world_velocity[0, 2] = .2
        assert not damping(s, offset[:2])[0].any()
        s.loads[0, 1] = 5.
        s.world_velocity[0, 2] = -.1
        assert not damping(s, offset[:2])[0].any()


def test_clock_clipping_and_handoff():
    for first in (1, 2):
        s = sample()
        brake = FrontDamping()
        def tick(k, age):
            return brake.step(k, age, [.8, 0., .8], np.zeros(3), s)
        assert not tick(0, -1).any()
        s.world_velocity[0] = [1.2, 0., -.3]
        delta = np.array([tick(first+i, i) for i in range(25)])
        assert not delta[0].any() and not delta[-2:].any()
        assert 0 < abs(delta).max() <= .0400001
        assert abs(np.diff(delta, axis=0)).max() <= .0100001
        assert not delta[:, [2,3,6,7,10,11]].any()
        for k in range(1,25):
            if (first+k)%2:
                assert np.array_equal(delta[k],delta[k-1])


def test_sloped_reaction_brakes_forward_and_pitch_during_rise():
    for yaw in (0., .9, -2.1):
        s = sample(yaw)
        s.world_velocity = s.rot.inv().apply([[.9, .1, .09]])
        s.omega[0, 1] = .2
        offset = s.rot.inv().apply([.04, -.02, 0.])[0]
        assert not damping(s, offset[:2])[0].any()
        f, speed = damping(s, offset[:2], inclined=True)
        assert speed < 0
        tau = np.cross(s.feet[0]-s.pos[0]-offset, -f).sum(0)
        roll, pitch, turn = s.rot.apply(tau)[0]
        assert max(abs(roll), abs(turn)) < 1.e-12 and pitch < 0.
        assert (np.linalg.norm(f[:2, :2], axis=1) <= .08*(s.loads[0,:2]-5.)+1.e-12).all()
        vel = s.world_velocity + np.cross(s.rot.inv().apply(s.omega), s.feet[0]-s.pos[0])
        assert np.sum(-f*vel) < 0.
        assert np.isclose(np.sum(-f*vel), speed*(-f[:,2].sum()))
        s.world_velocity[0, 2] = 1.
        assert not damping(s, offset[:2], inclined=True)[0].any()


def test_combined_limit_and_trace_replay():
    from workbench.research.support.go2_gen2_deadline_front_damping import Combined, verify
    import pytest
    actor = np.zeros((32, 50))
    records = Combined()
    phase = np.array(["decel"]*24 + ["transfer"]*8)
    for k in range(32):
        actor[k,14:26] = min(.04,(k//2+1)*.01)
        fixed = np.zeros(12)
        if 4 <= k < 20:
            fixed[0] = .04
            fixed[4] = -.04
        records.apply(k, actor[k,14:26], fixed)
    log = np.array(records.rows)
    total = actor[:,14:26]+log[:,12:]
    assert abs(total).max() <= .04000001 and abs(np.diff(total,axis=0)).max() <= .01000001
    assert np.array_equal(total[::2],total[1::2])
    verify(log,actor,phase)
    log[12,12] = .02
    with pytest.raises(ValueError, match="different applied"):
        verify(log,actor,phase)
