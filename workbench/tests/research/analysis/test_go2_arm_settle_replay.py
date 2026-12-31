"""Check physical readings, delivered samples and replay timing separately."""
import numpy as np
import pytest

from workbench.research.analysis.go2_arm_settle import delivered, effects, yaw_entry


def test_raw_reconstruction_only_for_no_delay_and_no_noise():
    r = np.zeros((4, 59))
    r[:, 6], r[:, 10], r[:, 55] = 90., 42., 12.
    clean = delivered({}, {'delay': 0, 'gyro_sigma': 0.}, r)
    np.testing.assert_allclose(clean[0, [5, 6, 51]], [np.pi/2., 42., 12.])
    for case in ({'delay': 1, 'gyro_sigma': 0.}, {'delay': 0, 'gyro_sigma': .01}):
        with pytest.raises(ValueError):
            delivered({}, case, r)
        trace = {'domain_sensed': clean+1.}
        np.testing.assert_equal(delivered(trace, case, r), clean+1.)
        with pytest.raises(ValueError):
            delivered({'domain_sensed': clean[:-1]}, case, r)


@pytest.mark.parametrize('sign', [-1, 1])
def test_trim_entry_same_support_seam_and_ineligible_request(sign):
    s = np.zeros((200, 52))
    for i in range(10):
        s[20*i:20*(i+1), 6:10] = [0., 72., 66., 0.] if i%2 else [60., 0., 0., 66.]
    u = [.8, 0., .8*sign]
    assert yaw_entry(s, [0, .35, .8]) is None
    for speed, first in ((.857, None), (.87, 120)):
        s[:, 5] = (sign*(2.85+speed*np.arange(len(s))*.01)+np.pi)%(2.*np.pi)-np.pi
        d = yaw_entry(s, u)
        assert d['max_rate'] == pytest.approx(speed) and d['first_trim'] == first
    s[:, 6:10] = [50., 50., 50., 50.]
    assert yaw_entry(s, u)['max_rate'] is None


def test_no_command_change_has_no_timestamp():
    assert effects(np.zeros(3)) == dict(count=0, first=None, last=None, peak_rad=0.)
    assert effects(np.array([0., .005, 0., .001])) == dict(count=2, first=1, last=3, peak_rad=.005)
