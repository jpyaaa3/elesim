"""Support, actuator and scope invariants of the frozen-cruise intervention."""
import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_transfer as transfer


def observation():
    o = np.zeros(52)
    o[3] = -.17
    o[9] = -.65
    o[12:16] = [70., 72., 56., 50.]
    o[16:28] = np.repeat([0., .9, -1.65], 4)
    o[40:] = [.2, .15, 0., .2, -.15, 0., -.2, .15, 0., -.2, -.15, 0.]
    return o


@pytest.mark.parametrize("leg", range(4))
def test_exclude_swing_foot_and_request_restoring_couple(leg):
    o = observation()
    f = transfer.reaction(o, "place_" + transfer.LEGS[leg])
    x, y = o[40:].reshape(4, 3)[:, :2].T
    assert f[leg] == 0.
    assert abs(f.sum()) < 1.e-12 and abs(x @ f) < 1.e-12 and y @ f > 0.
    assert np.all(abs(f) <= .20*(o[12:16]-5.) + 1.e-12)
    o[12 + (leg ^ 1)] = 5.
    assert not transfer.reaction(o, "place_" + transfer.LEGS[leg]).any()


def test_yaw_world_rotation_and_left_right_reflection():
    o = observation()
    f = transfer.reaction(o, "transfer")
    q = transfer.joint_request(o, f)
    o[3] *= -1
    o[9] *= -1
    o[12:16] = o[12:16].reshape(2, 2)[:, ::-1].ravel()
    reflected = transfer.reaction(o, "transfer")
    np.testing.assert_allclose(reflected, f[[1, 0, 3, 2]], atol=1.e-12)
    reflected_q = transfer.joint_request(o, reflected).reshape(3, 4)[:, [1, 0, 3, 2]]
    reflected_q[0] *= -1.
    np.testing.assert_allclose(reflected_q.ravel(), q, atol=1.e-12)
    o[5] = np.pi/2
    xy = o[40:].reshape(4, 3)[:, :2]
    xy[:] = xy @ np.array([[0., 1.], [-1., 0.]]) + [2., 3.]
    np.testing.assert_allclose(transfer.reaction(o, "transfer"), reflected, atol=1.e-12)


def test_pitch_and_release():
    o = observation()
    o[3:5], o[9:11] = [0., .20], [0., 1.]
    f = transfer.reaction(o, "transfer")
    assert f[:2].min() > 0. and f[2:].max() < 0.
    for phase in ("settle", "walk", "hold", "decel"):
        assert not transfer.reaction(o, phase).any()
    o[10] = -.4
    assert not transfer.reaction(o, "transfer").any()
    o[10] = .4
    o[40:] = 0.
    assert not transfer.reaction(o, "transfer").any()


def trial():
    phases = np.array(["walk", "walk", "transfer", "transfer", "walk", "decel",
                       "decel", "transfer", "transfer", "place_RR", "place_RR",
                       "settle", "settle", "hold", "hold", "hold"])
    n = len(phases)
    targets = np.zeros((n, 50))
    targets[:, 0] = np.arange(n)
    targets[:, 1] = ~np.isin(phases, ["walk", "decel"])
    obs = np.tile(observation(), (n, 1))
    guard = transfer.Transfer(5)
    for k, phase in enumerate(phases):
        delta = np.full(12, .01*min(k//2 + 1, 4))
        base = np.linspace(-1.5, 1., 12)
        extra = guard.apply(k, phase, bool(targets[k, 1]), obs[k], base, delta)
        targets[k, 14:26] = delta
        targets[k, 26:38] = base + extra[transfer.LEG_ORDER]
    return dict(cts_transfer_guard=np.asarray(guard.rows), cts_transfer_base=np.asarray(guard.bases),
                robust_phase=phases, robust_targets=targets, robust_feedback=obs)


def test_continuous_transfer_releases_before_restart_then_rearms():
    phases = np.repeat(["walk", "transfer", "settle", "hold", "walk", "transfer", "settle", "hold"], 4)
    count = len(phases)
    t = np.zeros((count, 50))
    t[:, 0] = np.arange(count)
    t[:, 1] = phases != "walk"
    obs = np.tile(observation(), (count, 1))
    guard = transfer.Transfer(0)
    for k, phase in enumerate(phases):
        extra = guard.apply(k, phase, phase != "walk", obs[k], np.zeros(12), np.zeros(12))
        t[k, 26:38] = extra[transfer.LEG_ORDER]
    z = dict(robust_targets=t, robust_feedback=obs, robust_phase=phases,
             cts_transfer_guard=np.array(guard.rows), cts_transfer_base=np.array(guard.bases))
    assert t[4:8, 26:].any() and t[20:24, 26:].any()
    assert not t[phases == "walk", 26:].any()
    transfer.verify(dict(scene="test", n=20), z, (transfer.EVERY, {"test"}))
    with pytest.raises(ValueError):
        transfer.verify(dict(scene="test", n=20), z, ("transfer-impact", {"test"}))


def test_no_changes_before_final_position_and_no_cap_bypass():
    z = trial()
    extra = z["cts_transfer_guard"]
    assert not extra[:8].any() and extra[8].any() and not extra[-1].any()
    transfer.verify(dict(scene="test", n=5), z, ("transfer-m2", {"test"}))
    with pytest.raises(ValueError):
        transfer.verify(dict(scene="other", n=5), z, ("transfer-m2", {"test"}))


@pytest.mark.parametrize("key", ["cts_transfer_guard", "cts_transfer_base", "robust_targets",
                                 "robust_feedback"])
def test_reject_corruption(key):
    z = trial()
    z[key][8, 9 if key == "robust_feedback" else 0] += 3.
    with pytest.raises(ValueError):
        transfer.verify(dict(scene="test", n=5), z, ("transfer-impact", {"test"}))
