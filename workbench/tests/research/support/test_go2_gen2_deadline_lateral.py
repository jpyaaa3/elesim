from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.robot.go2.home_gait.equations import mirror
from workbench.research.support.go2_gen2_deadline_lateral import LateralTransfer, overlay, tripod
from workbench.tests.research.experiments.test_go2_gen2_pitch_support import sample


def setup(reflect=False):
    s = sample([78., 83., 0., 38.], reflected=reflect)
    s.world_velocity = np.array([[.09, .18 if reflect else -.18, 0.]])
    s.pos = np.array([[0., 0., .30]])
    b = SimpleNamespace(leg=3 if reflect else 2, age=9, step=4, swing_ticks=12,
                        done=[], fault="", hold=False, kp=np.full((4, 3), 90.))
    return b, s


@pytest.mark.parametrize("reflect", [False, True])
def test_passive_planar_reaction_with_no_extra_pitch_roll_or_yaw(reflect):
    b, s = setup(reflect)
    arms = s.feet[0]-s.pos[0]
    v = s.world_velocity[0, :2]
    f = tripod(arms, s.loads[0], v, b.leg)
    assert not f[b.leg].any()
    np.testing.assert_allclose(np.cross(arms, f).sum(axis=0), 0., atol=1.e-12)
    np.testing.assert_allclose(f[:, 2].sum(), 0., atol=1.e-12)
    # f is applied to ground. Its reaction on the body removes kinetic energy.
    assert f[:, :2].sum(0) @ v > 0.
    assert np.linalg.norm(f.sum(axis=0)) <= 12.000000001
    assert np.all(np.linalg.norm(f, axis=1) <= .15*np.maximum(s.loads[0]-5., 0.)+1.e-10)


def test_one_bad_contact_or_degenerate_geometry_has_zero_authority():
    b, s = setup()
    p = s.feet[0]-s.pos[0]
    assert not tripod(p, [20., 5., 100., 180.], [.2, 0.], b.leg).any()
    assert not tripod(p, s.loads[0], [.1, 0.], b.leg).any()
    assert not tripod(np.zeros_like(p), s.loads[0], [.8, .4], b.leg).any()
    with pytest.raises(ValueError):
        tripod(p, s.loads[0], [np.nan, .4], b.leg)


def test_mirrored_leg_major_position_offset_and_log():
    a, b = LateralTransfer(), LateralTransfer()
    left, s = setup()
    right, t = setup(True)
    u = np.linspace(-.02, .02, 12)
    saved = u.copy()
    for step in range(13):
        left.step = right.step = step
        left.age = right.age = 5+step
        y = a.target(80+step, left, s, u)
        z = b.target(80+step, right, t, mirror(u))
        np.testing.assert_allclose(mirror(y), z, atol=1.e-12)
        assert (y is not u) == (0 < step < 12)
        assert abs(y-u).max() <= .020000001
        assert not (y-u)[6:9].any()
    np.testing.assert_array_equal(saved, u)
    trace = a.export()["gen2_lateral_transfer"]
    assert trace.shape == (11, 34)
    np.testing.assert_allclose(trace[0, 10:]*2., trace[1, 10:])
    np.testing.assert_allclose(trace[-1, 10:], trace[0, 10:])
    assert not left.done


@pytest.mark.parametrize("field, value", [("age", 5), ("leg", None), ("leg", 1), ("done", [0]),
                                          ("hold", True), ("fault", "body_envelope")])
def test_no_action_on_handoff_forefoot_fault_or_settle(field, value):
    control = LateralTransfer()
    b, s = setup()
    setattr(b, field, value)
    original = np.arange(12, dtype=float)
    assert control.target(100, b, s, original) is original
    assert control.export()["gen2_lateral_transfer"].shape == (0, 34)


def test_overlay_only_in_damped_side_and_fails_closed_on_changed_sources():
    raw = """def detached():
    from go2_gen2_roll_pair import roll_target
    if True:
        if True:
            if True:
                if True:
                    if True:
                        if True:
                            finish=damp_side(LoadedFinish)(gait.ref,stand)
                states[-1]=finish.phase
    if replay:
        evidence.update(replay.finish())
"""
    output = overlay(raw)
    assert overlay(raw.encode()) == output.encode()
    assert output.count("lateral_transfer.target(") == 1
    assert "if last[2]:" in output
    for bad in (output, raw+raw, raw.replace("states[-1]", "other")):
        with pytest.raises(ValueError):
            overlay(bad)
