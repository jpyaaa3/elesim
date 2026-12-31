import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_edge_cohort as edge


def fixture():
    x = np.zeros((8,59))
    x[:,0] = np.arange(len(x))
    x[:,3] = .32
    x[:,10:14] = 50.
    x[:,44:56] = np.array([[.2,.12,0.],[.2,-.12,0.],[-.2,.1,0.],[-.2,-.1,0.]]).ravel()
    return x


def test_static_does_not_credit_unloaded_toe():
    x = fixture()
    com = x[:,1:4].copy()
    com[:,0] = np.arange(len(x))*.02
    d = edge.distances(x,com,6,False)
    assert d["static"] == pytest.approx(80.)
    assert all(v < 0 for v in d["projection"].values())
    assert edge.distances(x,com,6,True)["projection"] == {}
    x[6,11] = 5.
    assert edge.distances(x,com,6,True) is None


def test_height_transform_must_be_common():
    x = fixture()
    world = np.concatenate((x[:,None,1:4],x[:,44:56].reshape(-1,4,3)),axis=1)
    world[:,:,2] += np.arange(len(x))[:,None]*.01
    z = dict(rows=x,terrain_world=world)
    result = edge.world_rows(z,True)
    np.testing.assert_array_equal(result[:,1:4],world[:,0])
    assert x[-1,3] == .32
    world[-1,1,2] += .003
    with pytest.raises(AssertionError):
        edge.world_rows(z,True)
    world[-1,1,0] += .001
    with pytest.raises(ValueError,match="terrain xy"):
        edge.world_rows(z,True)


def test_no_use_of_post_failure_margin():
    rec = dict(mode="H",last_request="WQ",ok=False,stop_age_ticks=21,steps=205,
               first=dict(reason="tilt",servo_phase="decel",tick=121),
               stops=[dict(start=100,after_ticks=21,command="WQ")])
    assert edge.release(rec) is None
    rec.update(first={},ok=True,stop_age_ticks=105)
    rec["stops"][0]["after_ticks"] = 24
    assert edge.release(rec) == 100
