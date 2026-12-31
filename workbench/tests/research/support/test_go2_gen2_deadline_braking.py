"""Check the isolated pair, command scope, symmetry and unchanged handoff."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, mirror
from workbench.research.support.go2_gen2_deadline_braking import ForwardBrakeSupport, fore_pair, overlay
from workbench.tests.research.experiments.test_go2_gen2_pitch_support import sample


def brake_sample(reflected=False):
    s = sample([103., 72., 0., 11.], reflected=reflected)
    s.pos = np.array([[1., -2., .32]])
    s.feet[0, :, :2] += s.pos[0, :2]
    s.world_velocity = Rotation.from_euler("z", s.rpy[:, 2]).apply([.8, 0., 0.])
    return s


def test_bearing_reaction_has_only_nose_up_moment_about_base():
    s = brake_sample()
    pressure, _ = fore_pair(s)
    assert 0. < pressure.sum() <= 12.
    assert np.all(pressure <= .15*(s.loads[0, :2]-5.)+1.e-12)
    reactions = np.zeros((2, 3))
    reactions[:, 2] = pressure
    moment = np.cross(s.feet[0, :2]-s.pos[0], reactions).sum(axis=0)
    roll, pitch, yaw = Rotation.from_euler("z", -s.rpy[0, 2]).apply(moment)
    np.testing.assert_allclose([roll, yaw], 0., atol=1.e-12)
    assert -2.000001 <= pitch < 0.


@pytest.mark.parametrize("condition", ["swing", "rear", "slow", "retreat", "level", "outside"])
def test_requires_both_measured_feet_and_short_support(condition):
    s = brake_sample()
    if condition == "swing":
        s.loads[0, 1] = 5.
    if condition == "rear":
        s.loads[0, 2:] = 80.
    if condition == "slow":
        s.world_velocity *= .1
    if condition == "retreat":
        s.world_velocity *= -1.
    if condition == "level":
        s.rpy[0, 1] = 0.
    if condition == "outside":
        s.feet[0, 1] = s.feet[0, 0]
    assert not fore_pair(s)[0].any()
    s.loads[0, 1] = np.nan
    with pytest.raises(ValueError):
        fore_pair(s)


def test_mirror_and_bounds_no_memory_or_landing_authority():
    zero = np.zeros(3)
    base = np.linspace(-1., 1., 12)
    a, b = ForwardBrakeSupport(), ForwardBrakeSupport()
    s, t = brake_sample(), brake_sample(True)
    for age in range(-1, 26):
        x = a.target(324+age, age, [.8, 0., -.8], zero, s, base)
        y = b.target(324+age, age, [.8, 0., .8], zero, t, base)
        np.testing.assert_allclose(mirror((x-base)[LEG_ORDER]), (y-base)[LEG_ORDER], atol=1.e-12)
        assert abs(x-base).max() <= .04000001
        assert not (x-base)[LEG_ORDER][6:].any()
        assert (x is not base) == (0 <= age < 23)
    np.testing.assert_array_equal(base, np.linspace(-1., 1., 12))
    trace = a.export()["gen2_fore_support"]
    assert trace.shape == (24, 20)
    np.testing.assert_array_equal(trace[:, 1], np.arange(24))
    np.testing.assert_allclose(trace[10, 8:], trace[11, 8:])
    assert not trace[-1, 6:].any()
    assert a.target(400, 5, [.8, 0., 0.], zero, s, base) is not base
    for other in ([-.8, 0., .8], [0., .35, .8], [0., 0., -.8]):
        assert a.target(400, 5, other, zero, s, base) is base
        assert a.target(400, 5, [.8, 0., 0.], other, s, base) is base


def test_overlay_preserves_other_sources_and_rejects_partial_anchors():
    source = """def trial():
    roll_log=[]
    if True:
        if True:
            demand = 20*(gait.cts[0]-s.q[0])-.5*dq
            goal=robust.target(k,sensed,u,gait.cts[0],False,
                               'walk' if age<0 else 'decel')
    if replay:
        evidence.update(replay.finish())
    evidence.update(surface_trace.export())
"""
    text = overlay(source)
    assert text.encode() == overlay(source.encode())
    assert text.count("fore_support.target(") == 1
    assert "demand = 20*(brake_base-s.q[0])-.5*dq" in text
    assert "robust.target(k,sensed,u,brake_base,False," in text
    assert text.endswith("    evidence.update(surface_trace.export())\n")
    assert "gait.cts[0]+=" not in text
    for changed in (text, source+source, source.replace("roll_log=[]", "")):
        with pytest.raises(ValueError):
            overlay(changed)
