"""Body work, mirrored commands, actuator order and release-clock invariants."""
import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_brake_axis as brake


Q = np.repeat([.0, .8, -1.6], 4)
LOAD = np.full(4, 45.)


def probe(rate, load=LOAD, prev=LOAD):
    return brake.axis(np.zeros(3), np.array(rate), Q, load, prev)


def test_signed_power_and_jacobian():
    rpy, gyro = np.array([.2, -.05, .7]), np.array([.17, -.35, .9])
    q = Q + np.linspace(-.12, .09, 12)
    delta, info = brake.axis(rpy, gyro, q, LOAD, LOAD)
    assert info["rank"] == 2 and info["power_w"] < 0.
    assert abs(delta).max() <= .005000001
    f = np.array(info["ground_n"])
    assert abs(f.sum()) < 1.e-10
    # Verify virtual work by perturbing the actual joint coordinates.
    dq = np.linspace(.15, -.32, 12)
    def z(angles):
        pos, _ = brake.leg_motion(angles[None], np.zeros((1, 12)))
        return brake.Rotation.from_euler("xyz", rpy).apply(pos[0])[:, 2]
    rate = (z(q+1.e-6*dq)-z(q-1.e-6*dq))/2.e-6
    np.testing.assert_allclose(20.*delta @ dq, rate @ f, atol=1.e-9)
    rev, _ = brake.axis(rpy, -gyro, q, LOAD, LOAD)
    np.testing.assert_allclose(rev, -delta)


def test_support_and_uncontrollable_axes():
    front = np.array([30., 40., 7., 0.])
    d, info = probe([0., 1., 0.], prev=front)
    assert info["rank"] == 1 and np.max(abs(d)) < 1.e-12
    d, info = probe([1., 0., 0.], load=front)
    assert info["ground_n"][0] > 0 > info["ground_n"][1]
    assert not d.reshape(3, 4)[:, 2:].any()
    d, info = probe([0., 1., 0.], prev=np.array([60., 0., 0., 0.]))
    assert not d.any() and info["rank"] == 0
    d, info = probe([0., 1., 0.], load=np.array([40., 5., 0., 60.]))
    assert info["rank"] == 1 and info["ground_n"][0] < 0 < info["ground_n"][3]
    assert info["moment_nm"][0] != 0.
    with pytest.raises(ValueError):
        probe([1., np.nan, 0.])


def test_mirror_and_heading():
    rpy = np.array([.18, .09, .26])
    gyro = np.array([-.36, .72, .6])
    q = Q + np.linspace(.02, .09, 12)
    load = np.array([40., 55., 24., 60.])
    def reflect(v):
        return (v.reshape(3, 4)[:, [1, 0, 3, 2]] * np.array([[-1.], [1.], [1.]])).ravel()
    original, _ = brake.axis(rpy, gyro, q, load, LOAD)
    mirror, _ = brake.axis(rpy*[-1, 1, -1], gyro*[-1, 1, -1], reflect(q), load[[1, 0, 3, 2]], LOAD)
    shifted, _ = brake.axis(rpy+[0., 0., .77], gyro, q, load, LOAD)
    np.testing.assert_allclose(mirror, reflect(original), atol=1.e-12)
    np.testing.assert_allclose(shifted, original, atol=1.e-12)


@pytest.mark.parametrize("start", [3, 4])
def test_motor_replay_and_return(start):
    n = start + 24
    fb = np.zeros((n, 52))
    fb[start-1, 0] = .8
    fb[:, 10] = .8
    fb[:, 12:16] = LOAD
    fb[:, 16:28] = Q
    y = np.zeros((n, 50))
    y[:, 0] = np.arange(n)
    y[:, 26:] = np.tile(Q, 2)
    rows = np.zeros((n+1, 59))
    rows[:, 20:32] = Q
    writes = np.zeros((n, 19))
    writes[:, 0] = 1.
    z = dict(rows=rows, write=writes, robust_targets=y, robust_feedback=fb,
             robust_phase=np.repeat("decel", n), trace=np.zeros((n, 39)))
    a = brake.window(z, start)
    assert a["returned"] and len(a["actions"]) == 12 and len(a["ticks"]) == 24
    assert a["ticks"][0]["plus"] == 0 if start % 2 else a["ticks"][0]["plus"] > 0
    assert all(t["plus"] == t["minus"] and t["legacy"] == 0. for t in a["ticks"])
    assert a["ticks"][-1]["plus"] == 0.
    # Engine-only world velocity and foot positions must not enter this channel.
    fb[:, 6:9] = 12.
    fb[:, 40:] = -4.
    assert a == brake.window(z, start)
    assert not brake.window(z, n)["reached"]
    y[start, 1] = 1
    with pytest.raises(ValueError):
        brake.window(z, start)


def test_held_contact_loss_and_unwind():
    n = 28
    fb = np.zeros((n, 52))
    fb[3, 0] = .8
    fb[:, 10] = .8
    fb[:, 12:16] = LOAD
    fb[5, 12] = 5.
    fb[:, 16:28] = Q
    y = np.zeros((n, 50))
    y[:, 0] = np.arange(n)
    y[:, 26:] = np.tile(Q, 2)
    rows = np.zeros((n+1, 59))
    rows[:, 20:32] = Q
    rows[:, 10:14] = LOAD
    rows[7, 11] = 0.
    writes = np.zeros((n, 19))
    writes[:, 0] = 1.
    z = dict(rows=rows, write=writes, robust_targets=y, robust_feedback=fb,
             robust_phase=np.repeat("decel", n), trace=np.zeros((n, 39)))
    a = brake.window(z, 4)
    assert [t["age"] for t in a["ticks"] if t["lost"]] == [1]
    assert [t["age"] for t in a["ticks"] if t["physical_low"]] == [3]
    assert a["actions"][-1]["power_w"] == 0.
    assert not any(a["actions"][-1]["ground_n"])
    assert a["returned"]
