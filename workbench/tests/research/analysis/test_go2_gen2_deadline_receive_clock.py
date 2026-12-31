"""Regression checks for the public 1230 preflight, with no physics rollout."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def clock(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_receive_clock
    return go2_gen2_deadline_receive_clock


def toe_z(angles, side, roll=0.):
    """Independent planar toe height including the link's 2 mm collision offset."""
    hip, thigh, calf = angles
    angle = hip + roll
    depth = .213*(np.cos(thigh)+np.cos(thigh+calf))-.002*np.sin(thigh+calf)
    return side*(.0465*np.sin(roll)+.0955*np.sin(angle))-depth*np.cos(angle)


def refresh_motor(z):
    x, y, tr = z["rows"], z["robust_targets"], z["trace"]
    y[:,38:50] = y[:,26:38]+y[:,14:26]
    demand = 20.*(y[:,38:50]-x[:-1,20:32])
    tr[:,3:15], tr[:,15:27] = demand, np.clip(demand,-23.5,23.5)
    z["write"][:,7:19] = tr[:,15:27].reshape(-1,3,4).transpose(0,2,1).reshape(-1,12)


def archive(t=4, leg=2, delay=0, n=32):
    x, y, f = np.zeros((n+1,59)), np.zeros((n,50)), np.zeros((n,52))
    w = np.zeros((n,19))
    w[:,0] = 1.
    k = t+t%2+delay
    x[:,0] = np.arange(n+1)
    x[:,3] = .34
    x[:,20:32] = np.repeat([0.,.75,-1.5],4)
    x[:,10+leg-2] = 120.
    x[:,10+5-leg] = 75.
    x[:k,10+leg] = 35.
    x[k,10+leg] = 15.
    # Successive changes separate translation, attitude and knee motion.
    x[t+10:,3] += .006
    x[t+13:,4] = 3.
    x[t+17:,28+leg] += .04
    for i in range(4):
        q = x[:,20+i:32:4].T
        x[:,46+3*i] = x[:,3]+toe_z(q,(-1)**i,np.deg2rad(x[:,4]))
    y[:,0] = np.arange(n)
    y[:,26:38] = x[:-1,20:32]
    f[:t,:3] = [.8,0.,.8]
    f[:,3] = np.deg2rad(x[:-1,4])
    f[:,12:16] = x[:-1,10:14]
    f[:,16:28] = x[:-1,20:32]
    z = dict(rows=x,robust_targets=y,robust_feedback=f,write=w,trace=np.zeros((n,39)),
             robust_phase=np.array(["walk"]*t+["decel"]*(n-t)))
    refresh_motor(z)
    return z


@pytest.mark.parametrize("t,leg,delay",[(4,2,0),(5,3,0),(4,3,8)])
def test_first_write_direction_force_and_clock(clock,t,leg,delay):
    z = archive(t,leg,delay)
    ms, found, load, gains, points = clock.measure(z,t)
    assert (ms,found,load) == (10*(t%2+delay),leg,15.)
    assert [row[0] for row in points] == [10,20,40,80,110,160,240]
    q = np.array([0.,.75,-1.5])
    side = (-1)**leg
    before = toe_z(q,side)
    gradient = np.array([(toe_z(q+d,side)-toe_z(q-d,side))/(2.e-5)
                         for d in np.eye(3)*1.e-5])
    first = np.clip(-.036*gradient/max(abs(gradient)),-.009,.009)
    expected = [1000.*(toe_z(q+sign*first,side)-before) for sign in (1,-1)]
    np.testing.assert_allclose(gains,expected,atol=1.e-8,rtol=0.)
    assert gains[0] < 0. < gains[1]


def test_uses_preceding_goal_and_observed_pose_for_height_partition(clock):
    z = archive()
    # Two held samples of an actor offset enter the +10 and +20 ms goals.
    z["robust_targets"][4:6,24] = .003
    refresh_motor(z)
    points = clock.measure(z,4)[-1]
    q = np.array([0.,.75,-1.5])
    start = 1000.*(.34+toe_z(q,1.)-.022)
    after = 1000.*(.34+toe_z(q+[0.,0.,.003],1.)-.022)
    assert points[0][1:4] == pytest.approx([0.,start,after])
    assert points[1][3] == pytest.approx(after)
    assert points[2][3] == pytest.approx(start)
    assert points[4][5:] == pytest.approx([6.,0.,0.])
    assert points[5][6] > 0. and points[5][7] == pytest.approx(0.)
    assert points[6][7] < 0.
    for _,_,actual,goal,lower,base,attitude,joints in points:
        assert actual == pytest.approx(start+base+attitude+joints)
        assert lower <= goal


def test_motor_clipping_precedes_equivalent_height_change(clock):
    z = archive()
    plain = clock.measure(z,4)[3]
    # Only the receiving calf is at the positive motor limit. The upward
    # correction retains full authority and the downward one loses a component.
    z["robust_targets"][4,36] += 23.5/20.
    refresh_motor(z)
    clipped = clock.measure(z,4)[3]
    assert plain[0] < clipped[0] < 0.
    assert clipped[1] == pytest.approx(plain[1])


def test_unobservable_motor_write_is_not_a_measured_gain(clock):
    z = archive()
    z["robust_targets"][4,28:38:4] += 2.
    refresh_motor(z)
    with pytest.raises(ValueError,match="unobservable"):
        clock.measure(z,4)


@pytest.mark.parametrize("change",["no_turn","no_diagonal","too_late"])
def test_nonintervention_stays_out_of_signed_height_report(clock,change):
    z = archive(delay=10 if change=="too_late" else 0)
    if change=="no_turn":
        z["robust_feedback"][:4,2] = 0.
    elif change=="no_diagonal":
        z["rows"][:,13] = 7.
        z["robust_feedback"][:,15] = 7.
    assert clock.measure(z,4) is None


@pytest.mark.parametrize("change",["load","height","write","phase","truncated"])
def test_bad_measurements_cannot_enter_comparison(clock,change):
    z = archive(n=27 if change=="truncated" else 32)
    if change=="load":
        z["robust_feedback"][12,14] += .01
    elif change=="height":
        z["rows"][28,52] += .001
    elif change=="write":
        z["write"][4,15] += .1
    elif change=="phase":
        z["robust_phase"][27] = "walk"
    with pytest.raises((AssertionError,ValueError)):
        clock.measure(z,4)
