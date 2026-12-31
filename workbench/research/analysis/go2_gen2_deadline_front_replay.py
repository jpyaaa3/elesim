"""Independent replay of panel 1100 from delivered observations and signed writes."""
import json

import numpy as np
from scipy.spatial.transform import Rotation


LEG = np.arange(12).reshape(3, 4).T.ravel()


def toe(q):
    """Two front toe positions relative to the hip axes, in the trunk frame."""
    h, t, c = q.T
    d = .213*(np.cos(t)+np.cos(t+c))
    side = np.array([.0955, -.0955])
    return np.column_stack((-.213*(np.sin(t)+np.sin(t+c)),
                            side*np.cos(h)+d*np.sin(h),
                            side*np.sin(h)-d*np.cos(h)))


def virtual_work(q, force):
    # Central differences avoid using the controller's analytic Jacobian.
    eps = 1.e-6
    gradients = [(toe(q+e)-toe(q-e))/(2*eps) for e in eps*np.eye(3)]
    return np.einsum('kij,ij->ki', np.asarray(gradients), force)


def request(obs, origin, center):
    """Unbounded forefoot request on a tick already flagged by the edge detector."""
    rotation = Rotation.from_euler('xyz', obs[3:6])
    yaw = Rotation.from_euler('z', -obs[5])
    feet = obs[40:46].reshape(2, 3)
    arms = yaw.apply(feet-center)
    a, b = arms[:, 1]
    empty = np.zeros(12)
    if not a > 0 > b:
        return empty
    w = np.linalg.solve([[1., 1.], [a, b]], [1., 0.])
    x, _, z = w @ arms
    if x <= 0 or z >= -.15:
        return empty
    omega = rotation.apply(obs[9:12])
    vx, _, vz = yaw.apply(obs[6:9]+np.cross(omega, w @ feet-origin))
    ratio = min(x/-z, max(0., .5*(x/-z+vz/vx))) if vx > 0 else 0.
    speed = ratio*vx-vz
    if speed <= 0:
        return empty
    normal = min(20.*speed/(.12*(1.+ratio**2)),
                 np.min((obs[12:14]-5.)/w)*min(.12, .08/max(ratio, 1.e-12)))
    body = rotation.inv().apply(yaw.inv().apply([ratio, 0., -1.]))
    force = (normal*w)[:, None]*body
    result = empty.reshape(3, 4)
    result[:, :2] = virtual_work(obs[16:28].reshape(3, 4)[:, :2].T, force)/20.
    return result.ravel()


def replay(frames, obs, phase):
    n = len(phase)
    times = np.arange(n)
    lagged = np.maximum(0, times[:, None]-np.arange(3))
    match = (frames[lagged, 14:17] == obs[:, None, 6:9]).all(2)
    if not match.any(1).all() or np.any((match.sum(1) != 1) & (times >= 2)):
        raise ValueError("cannot establish delivered position")
    origin = frames[lagged[times, match.argmax(1)], 1:4]
    load = obs[:, 12:16]
    feet = obs[:, 40:52].reshape(-1, 4, 3)
    out = np.zeros((n, 12))
    if (load[0].min() <= 5 or np.linalg.norm(obs[0, 6:9]) >= .025
            or np.linalg.norm(obs[0, 9:12]) >= .12):
        return out
    bias = np.average(feet[0], axis=0, weights=load[0])-origin[0]
    bias[2] = 0.
    center = origin+Rotation.from_euler("z", obs[:, 5]-obs[0, 5]).apply(bias)
    edge = feet[:, 1]-feet[:, 0]
    inward = np.column_stack([edge[:, 1], -edge[:, 0]])
    projected = center[:, :2]+np.sqrt(np.maximum(0., origin[:, 2:3])/9.81)*obs[:, 6:8]
    danger = (np.sum(inward*(projected-feet[:, 0, :2]), axis=1) < 0)
    danger &= (load[:, :2] > 5.).all(1) & (np.linalg.norm(inward, axis=1) > .001)
    danger &= (np.einsum("nij,nj->ni", feet[:, 2:, :2]-feet[:, :1, :2], inward) > 0).all(1)
    danger &= origin[:, 2] > 0
    for t in np.flatnonzero((phase[1:] == "decel") & (phase[:-1] == "walk"))+1:
        if frames[t-1, 56] <= 0:
            continue
        for k in range(t, min(n, t+24)):
            if phase[k] != 'decel':
                break
            if obs[k, :3].any():
                continue
            if k % 2:
                out[k] = out[k-1]
                continue
            goal = np.zeros(12)
            if k > t and danger[k-1:k+1].all() and not obs[k-1, :3].any():
                goal = request(obs[k], origin[k], center[k])
                bound = .01*min(4, (23-k+t)//2)
                goal *= min(1., bound/max(1.e-12, abs(goal).max()))
            out[k] = np.clip(goal, out[k-1]-.01, out[k-1]+.01)
    return out


def check(z, *, baseline=False):
    obs, frames, phase = z['robust_feedback'], z['rows'], z['robust_phase']
    targets, writes = z['robust_targets'], z['write']
    expected = replay(frames, obs, phase)
    learned = targets[:, 14:26]
    total = np.empty_like(learned)
    previous = np.zeros(12)
    for k in range(len(phase)):
        if k % 2 == 0:
            previous = np.clip(learned[k]+expected[k], np.maximum(-.04, previous-.01),
                               np.minimum(.04, previous+.01))
        total[k] = previous
    extra = total-learned
    if not baseline:
        np.testing.assert_allclose(z['front_damping'], np.c_[expected, extra], atol=1.e-8, rtol=0.)
    slots = np.flatnonzero(np.any(abs(extra) > 1.e-9, axis=1))
    force = slots[writes[slots, 1] == 0]
    position = slots[writes[slots, 1] == 1]
    np.testing.assert_allclose(writes[position, 7:], targets[position, 38:], atol=4.e-6, rtol=1.e-7)
    q, dq = frames[force, 20:32], frames[force, 32:44]
    case = json.loads(str(z["case"]))
    gain = np.tile(case["physical"]["leg_gain"], 3) if "physical" in case else case.get('gain', 1.)
    lo = np.clip(23.5*(-1-dq/30), -23.5, 0)
    hi = np.clip(23.5*(1-dq/30), 0, 23.5)
    def motor(target):
        return np.clip((20*(target-q)-.5*dq)*gain, lo, hi)[:, LEG]
    sent = targets[force, 38:]
    np.testing.assert_allclose(motor(sent), writes[force, 7:], atol=4.e-6, rtol=1.e-7)
    original = sent if baseline else sent-extra[force]
    difference = motor(original+extra[force])-motor(original)
    return dict(ticks=slots.tolist(), torque=float(abs(difference).max(initial=0.)),
                peak=float(abs(total).max()), slew=float(abs(np.diff(total, axis=0)).max()),
                held=int(len(position)), fixed=float(abs(expected).max()), peak_extra=float(abs(extra).max()))


def first_effect(original, trial):
    """Test the first causal write against the unmodified trajectory at that tick."""
    control, command = original["write"], trial["write"]
    delta = trial["front_damping"][:, 12:]
    ticks = np.flatnonzero((abs(delta) > 1.e-12).any(1))
    if not len(ticks):
        np.testing.assert_array_equal(control, command)
        np.testing.assert_array_equal(original["rows"], trial["rows"])
        return None
    k = int(ticks[0])
    if k % 2 or command[k, 1] or trial["robust_phase"][k] != 'decel':
        raise ValueError("first damping action outside the CTS brake")
    np.testing.assert_array_equal(control[:k], command[:k])
    np.testing.assert_array_equal(original["rows"][:k+1], trial["rows"][:k+1])
    np.testing.assert_array_equal(original["robust_feedback"][:k+1], trial["robust_feedback"][:k+1])
    a, b = original["robust_targets"][k], trial["robust_targets"][k]
    np.testing.assert_array_equal(a[:26], b[:26])
    # Both the original CTS target and its actor-adjusted counterpart must
    # move by the same amount. Use only the original state for torque replay.
    np.testing.assert_allclose(b[26:], a[26:]+np.tile(delta[k], 2), rtol=0., atol=2.e-7)
    case = json.loads(str(original["case"]))
    gain = np.tile(case["physical"]["leg_gain"], 3) if "physical" in case else case.get("gain", 1.)
    frame = original["rows"][k]
    q, dq = frame[20:32], frame[32:44]
    lo = np.clip(23.5*(-1-dq/30), -23.5, 0)
    hi = np.clip(23.5*(1-dq/30), 0, 23.5)
    raw = (20.*(a[38:50]-q)-.5*dq)*gain
    before = np.clip(raw, lo, hi)[LEG]
    after = np.clip(raw+20.*delta[k]*gain, lo, hi)[LEG]
    np.testing.assert_allclose(control[k, 7:], before, rtol=1.e-7, atol=4.e-6)
    np.testing.assert_allclose(command[k, 7:], after, rtol=1.e-7, atol=4.e-6)
    outside = np.flatnonzero(trial["robust_phase"][ticks] != "decel")
    return dict(k=k, measured=float(abs(command[k, 7:]-control[k, 7:]).max()),
                predicted=float(abs(after-before).max()),
                outside=ticks[outside].tolist())
