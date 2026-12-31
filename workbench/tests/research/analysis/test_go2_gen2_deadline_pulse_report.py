"""Verify fixed-frame angular and load responses and reject unpaired probes."""
from copy import deepcopy
import numpy as np
import pytest
from workbench.research.analysis.go2_gen2_deadline_pulse_report import pair


def sample():
    o = dict(gyro_rad_s=[0., 1., .2], rpy_rad=[0., 0., .8], ground_n=[-1., -1., 1., 1.], loads_n=[50.]*4)
    state = dict(gyro_rad_s=o["gyro_rad_s"], loads_n=o["loads_n"])
    expected = dict(k=32, age=8, observation=o, states=[state]*4, motors={1: np.ones(12)*.1, -1: np.ones(12)*-.1})
    def record(sign):
        f = (np.array(o["ground_n"])*sign).tolist()
        applied = dict(gyro_rad_s=[0.,1.-sign*.125,.2], loads_n=(np.array(f)+50.).tolist())
        return dict(original=dict(passed=False), scene="public", hashes=["ref", "candidate"],
                    writer=dict(first=32, trigger=32), observation=dict(o, ground_n=f),
                    torque_delta_nm=expected["motors"][sign].tolist(),
                    after=[dict(j=i+1, original=state, pulse=applied) for i in range(4)])
    return expected, record(1), record(-1)


def test_signed_response():
    result = pair(*sample())
    np.testing.assert_allclose(result["response"], [[-.125, 2.]]*4, atol=1.e-10)
    # The mock puts more load on the upward-requested feet, deliberately
    # the opposite of the physical reaction we would expect to measure.
    np.testing.assert_allclose(result["relative"][1], [[-.125, -2.],[.125,2.]])
    assert not result["asymmetric"] and not any(result["lost"])


def test_timing_and_force_identity():
    x, a, b = sample()
    for key, value in (("writer", dict(first=32,trigger=31)), ("after", b["after"][:-1]),
                       ("observation", a["observation"]), ("scene", "other")):
        bad = deepcopy(b)
        bad[key] = value
        with pytest.raises((AssertionError, ValueError)):
            pair(x, a, bad)
    with pytest.raises(ValueError):
        pair(None, a, b)


def test_foot_height_components_conserve_both_hind_heights():
    from workbench.research.analysis.go2_gen2_deadline_pulse_window import separate
    from scipy.spatial.transform import Rotation
    rows = np.zeros((2,59))
    rows[1,3] = .01
    rows[1,4:7] = [6., -2., 35.]
    p0 = np.array([[.2,.12,-.3],[.2,-.12,-.3],[-.2,.12,-.3],[-.2,-.12,-.3]])
    p1 = p0.copy()
    p1[2,2] += .02
    p1[3,2] -= .03
    rows[0,44:56] = p0.ravel()
    rows[1,44:56] = (Rotation.from_euler("xyz",rows[1,4:7],degrees=True).apply(p1)+rows[1,1:4]).ravel()
    d = separate(rows,0,1)
    np.testing.assert_allclose(d[:,0],10.)
    np.testing.assert_allclose(d[:2,2],0.,atol=1.e-10)
    assert d[2,2] > 0 > d[3,2]
    np.testing.assert_allclose(d, -separate(rows,1,0),atol=1.e-10)
