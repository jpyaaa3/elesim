from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_gen2_deadline_front_replay import replay, virtual_work
from workbench.research.experiments.go2_repair_finish import _reaction_torque
from workbench.research.support.go2_gen2_deadline_front_damping import FrontDamping


def test_independent_toe_work_matches_controller():
    rng = np.random.default_rng(226101)
    for _ in range(40):
        q = rng.uniform([-.5, .1, -2.3], [.5, 1.4, -.7], size=(4, 3))
        force = rng.normal(size=(4, 3))*10
        np.testing.assert_allclose(virtual_work(q[:2], force[:2]),
                                   _reaction_torque(q, force)[:2].T, atol=2.e-8, rtol=0)


@pytest.mark.parametrize("yaw", [.3, -2.1])
@pytest.mark.parametrize("first", [5, 6])
def test_replay_uses_delayed_position_and_global_tick(yaw, first):
    n = first+31
    frames = np.zeros((n+1, 59))
    obs = np.zeros((n, 52))
    phases = np.array(["walk"]*first+["decel"]*24+["transfer"]*7)
    frames[:, 1] = np.arange(n+1)*.01
    frames[:, 3] = .33
    frames[:first, 56] = .8
    frames[:, 16] = -np.arange(n+1)*.0001
    frames[first-2:, 14:16] = [np.cos(yaw), np.sin(yaw)]
    frames[first+9:, 14:16] = 0.
    obs[:first, 0] = .8
    obs[:, 5] = yaw
    obs[:, 10] = .05
    obs[:, 12:16] = [90., 75., 15., 30.]
    obs[:, 16:28] = np.repeat([.1,.65,-1.4],4)
    rotation = Rotation.from_euler("z", [yaw])
    foot = rotation.apply([[.2,.12,-.31],[.16,-.11,-.31],[-.17,.12,-.32],[-.18,-.11,-.31]])
    calc = FrontDamping(inclined=True)
    expected = []
    for k in range(n):
        j = max(0, k-2)
        obs[k, 6:9] = frames[j, 14:17]
        feet = foot+frames[j,1:4]
        obs[k,40:] = feet.ravel()
        sample = SimpleNamespace(pos=frames[j:j+1,1:4], rpy=obs[k:k+1,3:6], feet=feet[None],
            loads=obs[k:k+1,12:16], rot=rotation.inv(), omega=obs[k:k+1,9:12],
            world_velocity=obs[k:k+1,6:9],q=obs[k:k+1,16:28])
        expected.append(calc.step(k,k-first,[.8,0.,.8],obs[k,:3],sample))
    assert np.max(np.abs(expected)) > 0.
    np.testing.assert_allclose(replay(frames,obs,phases), expected, atol=1.e-8, rtol=0)
    obs[4,6] = 99.
    with pytest.raises(ValueError, match="delivered position"):
        replay(frames,obs,phases)


def test_first_effect_catches_shifted_reference_and_saturated_motor():
    from workbench.research.analysis.go2_gen2_deadline_front_replay import first_effect
    def sample():
        return dict(write=np.zeros((4,19)), robust_targets=np.zeros((4,50)),
                    robust_feedback=np.zeros((4,52)), rows=np.zeros((5,59)),
                    front_damping=np.zeros((4,24)), case="{}",
                    robust_phase=np.array(["walk","decel","decel","transfer"]))
    original, trial = sample(), sample()
    assert first_effect(original, trial) is None
    trial["front_damping"][2:,12] = .01
    trial["robust_targets"][2, [26,38]] = .01
    trial["write"][2,7] = .2
    assert first_effect(original, trial)["outside"] == [3]
    trial["robust_targets"][2,26] += .005
    with pytest.raises(AssertionError):
        first_effect(original,trial)
    trial["robust_targets"][2,26] -= .005
    for r in (original,trial):
        r["robust_targets"][2,[26,38]] += 1.5
        r["write"][2,7] = 23.5
    assert first_effect(original, trial)["measured"] == 0.
    trial["write"][2,7] -= .01
    with pytest.raises(AssertionError):
        first_effect(original,trial)
