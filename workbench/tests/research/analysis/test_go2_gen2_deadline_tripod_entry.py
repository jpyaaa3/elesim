"""Test the 230 ms torque / 240 ms pose convention and the independent FK bound."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def entry(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_tripod_entry
    return go2_gen2_deadline_tripod_entry


def test_exact_interior_minimum_is_bracketed(entry):
    # The kinematic bound deliberately admits all joint angles in its box.
    # With a level trunk, align the two long links and the sphere offset,
    # then roll the hip to align their combined reach with world vertical.
    reach = .213 + np.hypot(.213, .002)
    angle = np.arctan2(.0955, reach)
    optimum = np.array([[-side*angle, 0., -np.arctan2(.002, .213)] for side in (1,-1,1,-1)])
    exact = .31 - .022 - np.hypot(.0955, reach)
    up = np.array([0.,0.,1.])
    np.testing.assert_allclose(entry.clearance(.31,up,optimum), exact, atol=1.e-14)
    # All three optima lie strictly inside their grid cells.
    q = optimum + [.008, -.009, .008]
    low, high = entry.lowest(.31,up,q)
    assert np.all(low < exact) and np.all(high > exact)
    curvature = (.0955 + reach) + reach + np.hypot(.213,.002)
    np.testing.assert_allclose(high-low, .020**2*curvature/8., atol=1.e-15, rtol=0.)
    assert np.all(high-low < .00006)
    finer_low, finer_high = entry.lowest(.31,up,q,divisions=8)
    np.testing.assert_allclose(finer_high-finer_low, (high-low)/4., atol=1.e-15, rtol=0.)
    assert np.all(finer_low <= exact) and np.all(exact <= finer_high)


@pytest.mark.parametrize("radius,up", [(0.,[0,0,1]), (.041,[0,0,1]), (.04,[0,0,2])])
def test_no_larger_box_or_non_unit_axis(entry, radius, up):
    with pytest.raises(ValueError):
        entry.lowest(.3, np.array(up), np.zeros((4,3)), radius=radius)


def independent(z, rpy, q):
    """Compose the four leg transforms without using the compact FK equations."""
    body = Rotation.from_euler("xyz",rpy,degrees=True)
    result = []
    for i,(hip,thigh,knee) in enumerate(q):
        front, left = (1 if i<2 else -1), (1 if not i%2 else -1)
        p = Rotation.from_euler("y",knee).apply([-.002,0.,-.213])
        p = Rotation.from_euler("y",thigh).apply(p + [0.,0.,-.213])
        p = Rotation.from_euler("x",hip).apply(p + [0.,left*.0955,0.])
        p = body.apply(p + [front*.1934,left*.0465,0.])
        result.append(z + p[2] - .022)
    return np.asarray(result)


def sample():
    t, n = 2, 34
    k = t+24
    x, y, fb = np.zeros((n+1,59)), np.zeros((n,50)), np.zeros((n,52))
    phase = np.array(["walk"]*t+["decel"]*26+["transfer"]*(n-t-26))
    x[:,0], y[:,0] = np.arange(n+1), np.arange(n)
    fb[t-1,:3] = [.8,0.,.8]
    fb[k+5:,:3] = [-.8,0.,0.]  # A later restart cannot supply another supporting tick.
    x[:n,56:59] = fb[:,:3]
    fb[k:,12:16] = [60.,50.,5.,0.]
    fb[k+2,14] = 5.1
    fb[k+4:,15] = 10.
    x[:n,10:14] = fb[:,12:16]
    y[k+2:,1] = 1.
    z, rpy = .32, [8.,-5.,32.]
    q = np.array([[.1,.7,-1.5],[-.1,.8,-1.4],[.2,1.,-1.3],[-.2,1.1,-1.2]])
    x[k,3],x[k,4:7] = z,rpy
    x[k,20:32] = q.T.ravel()
    x[k,46:56:3] = independent(z,rpy,q) + .022
    base = q + [.01,-.05,.04]
    y[k-1,26:38] = base.T.ravel()
    y[k-1,14:26] = .001
    y[:,38:] = y[:,14:26] + y[:,26:38]
    writes = np.zeros((n,19))
    writes[:,0] = 1.
    writes[:,1] = y[:,1]
    return dict(rows=x,robust_targets=y,robust_feedback=fb,robust_phase=phase,write=writes),t,base


def test_clock_uses_previous_base_before_residual_and_current_body(entry):
    z,t,q = sample()
    r = entry.inspect(z,t)
    assert r["count"] == 2 and r["first"] == 2
    assert r["double"] is None and r["last_ms"] == 280
    expected = independent(.32,[8.,-5.,32.],q)
    np.testing.assert_allclose(r["request"], 1000.*expected[2:], atol=1.e-10)
    assert r["error_mm"] < 1.e-9
    assert np.all(r["lower"] <= r["request"])


def test_two_samples_need_not_reuse_the_same_three_legs(entry):
    loads = np.array([[10.,10.,5.,5.],[10.,10.,5.01,0.],[10.,10.,0.,5.01]])
    assert entry.tripod(loads) == (1,1)
    assert entry.tripod(loads[:2]) == (1,None)
    assert entry.tripod(loads[:1]) == (None,None)


@pytest.mark.parametrize("bad", ["early", "late", "delayed", "pose", "torque", "control",
                                   "restart", "release_zero"])
def test_timing_and_height_mismatch_rejected(entry,bad):
    z,t,_ = sample()
    k = t+24
    if bad in ("early", "late"):
        z["robust_targets"][k+1 if bad=="early" else k+2,1] = int(bad=="early")
        z["write"][:,1] = z["robust_targets"][:,1]
    elif bad == "delayed":
        z["robust_feedback"][k,13] = 0.
    elif bad == "pose":
        z["rows"][k,52] += .002
    elif bad == "control":
        z["write"][k,1] = 1.
    elif bad == "restart":
        z["robust_feedback"][k,0] = .8
    elif bad == "release_zero":
        t = 0
    else:
        z["robust_targets"][k-1,1] = 1.
        z["write"][k-1,1] = 1.
    with pytest.raises(ValueError):
        entry.inspect(z,t)


def test_public_original_torque_and_handoff(entry):
    from workbench.research.analysis.go2_gen2_deadline_brake_authority import _torque
    from workbench.research.analysis.go2_gen2_deadline_motor_pair import validated_output

    base = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not all((base/name).exists() for name in ("v2-raw1206","v2-match1215","v2-edge1214world/edge.json")):
        pytest.skip("public paired recordings unavailable")
    entry.check_model()
    cases = []
    for seed in (226101,226102):
        for row in entry.baseline(base,seed)[1]["parent"].values():
            with entry.source(base/"v2-raw1206",row) as z:
                f = z["robust_feedback"]
                for stop in [*row["tracking"]["pauses"],row["stop"]]:
                    t = stop["release"]
                    if t < len(f) and entry.leg_motion(f[t-1,:3]) in ("WQ","WE"):
                        cases.append((seed,"v2-raw1206",row,t))
    assert len(cases) == 6
    for _,pair in entry.match.split(base):
        for seed,(item,row) in pair.items():
            cases.append((seed,"v2-match1215",row,item["release"]))
    assert len(cases) == 12
    for seed,folder,row,t in cases:
        with entry.source(base/folder,row) as z:
            entry.check_archive(z,row,"parent",seed)
            k = t+24
            mode, write, state = validated_output(z)
            y, fb = z["robust_targets"], z["robust_feedback"]
            assert not mode[t:k].any() and not fb[t:k+1,:3].any()
            np.testing.assert_array_equal(fb[:,:3], state[:-1,56:59])
            assert abs(y[k-1,14:26]).max() <= .04
            np.testing.assert_allclose(_torque(y[k-1,38:],state[k-1]),write[k-1],rtol=0.,atol=4.e-6)
            r = entry.inspect(z,t)
            end = t + 1 + r["last_ms"]//10
            actual = np.flatnonzero(mode[k:end])
            assert r["first"] == (int(actual[0]) if actual.size else None)
            assert r["error_mm"] < .001
