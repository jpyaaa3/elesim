from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_receive_ramp import verify
from workbench.research.experiments.go2_robust_receive_ramp import ReceiveRamp


def trajectory(delay, mirror=False, repeat=False):
    obs = np.zeros((28,52))
    obs[:,10] = .8
    obs[:,40::3] = [.08,-.05,-.09,.07]
    obs[:,6:10] = [75.,90.,70.,0.]
    obs[delay:,9] = 80.
    if mirror:
        for block in (obs[:,40::3],obs[:,6:10]):
            block[:] = block[:,[1,0,3,2]]
    stamps = np.arange(len(obs))+10
    if repeat:
        stamps[delay] -= 1
    return obs, stamps


def run(obs, stamps):
    ref = np.zeros((4,3))
    finish = SimpleNamespace(ref={"feet":ref}, departing=None, verify_departure=True,
                             power=4.5, swing_window=6)
    def sample(s):
        return SimpleNamespace(rpy=s[None,3:6], pos=s[None,:3], world_velocity=s[None,10:13],
                               feet=s[40:].reshape(1,4,3), loads=s[None,6:10])
    ramp = ReceiveRamp(sample(obs[0]),finish,stamps[0])
    for i,row in enumerate(obs[:-1]):
        ramp.step(i,sample(row),stamps[i],max(0.,1-i/24)**4.5)
    raw = dict(receive_trace=np.asarray(ramp.trace),write=obs[:-1],domain_sensed=obs,
               sensor_timestamp=np.repeat(stamps[:,None],4,axis=1),release_offset=0)
    return raw,ref


@pytest.mark.parametrize("mirror",[True,False])
@pytest.mark.parametrize("delay",[1,2,3,5,6,7,27])
def test_continuous_until_original_deadline(delay, mirror):
    raw,ref = run(*trajectory(delay,mirror))
    event = verify(raw,0,ref)
    assert event["wait"] == min(6,delay)
    assert event["received"] == (delay<=6)
    assert event["pair"] == ([1,2] if mirror else [0,3])
    assert np.all(np.diff(raw["receive_trace"][:25,5])<0)


def test_stale_loading_is_not_new_contact():
    raw,ref = run(*trajectory(2,repeat=True))
    assert verify(raw,0,ref)["wait"] == 3


@pytest.mark.parametrize("col,value",[(10,.4),(7,5.),(8,1.),(40,-.1),(49,-.1),(9,20.)])
def test_unchanged_without_support_or_geometry(col,value):
    obs,stamp = trajectory(4)
    obs[0,col] = value
    raw,ref = run(obs,stamp)
    assert verify(raw,0,ref) is None


def test_reacceleration_fails_even_if_deadline_met():
    raw,ref = run(*trajectory(4))
    raw["receive_trace"][3,5] = 1.
    with pytest.raises(ValueError):
        verify(raw,0,ref)
