"""D100-only camera clearance and hold-drift ablations. No physics outcomes."""
import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_three as t


@pytest.mark.parametrize('floors', [(-81.246, -173.653), (-77.496, -165.773), (-71.246, -155.543)])
def test_closure_and_home_are_preserved(floors):
    for a in t.d100():
        paths = t.candidates(a, floors)
        assert tuple(paths) == t.METHODS
        ref = paths['relief']
        assert np.array_equal(ref, t.transfer(a, *floors))
        for name, q in paths.items():
            t.validate(q)
            np.testing.assert_array_equal(q[0], ref[0])
            np.testing.assert_array_equal(q[:, [0,3]], ref[:, [0,3]])
            # The approach envelope is gone before any loaded correction.
            np.testing.assert_array_equal(q[300:990], ref[300:990])
            if name != 'relief':
                release = int(np.flatnonzero(q[:,3] <= np.deg2rad(90.)/5.)[0])
                minimum = np.deg2rad(3. if name == 'clear_hold' else 1.)
                assert np.all(q[30:release+1,1] >= minimum)
        assert np.all(paths[t.LEAD][1040:,1:3] == paths[t.LEAD][1040,1:3])
        assert np.all(paths['guard_early'][990:,1:3] == paths['guard_early'][990,1:3])
        assert np.array_equal(paths['guard_roll'][:,2], ref[:,2])
        assert np.array_equal(paths['guard_bend'][:,1], paths['guard'][:,1])


def test_near_vertex_and_far_vertex_mechanisms():
    _, near, far = t.d100()
    camera = t.candidates(near, (-77.496, -165.773))
    assert camera['relief'][65,1] < 0 and camera[t.LEAD][65,1] > 0
    hold = t.candidates(far, (-81.246, -173.653))
    delta = np.rad2deg(hold['relief'][1460,1:3]-hold['relief'][1040,1:3])*[1,5]
    assert delta == pytest.approx([3.90, 6.12], abs=.01)
    np.testing.assert_array_equal(hold[t.LEAD][1460], hold[t.LEAD][1040])


def synthetic_grid():
    return [dict(point=i, weights=[0.,0.,1.], q_deg=[-15.,-160.],
                 solutions=[dict(xy_mm=[-103., 100.+i], root=1, feature='side')])
            for i in range(1,46)]


def test_identical_methods_share_only_at_one_location(monkeypatch):
    monkeypatch.setattr(t, 'limits', lambda *args:(-81.246, -173.653))
    rows, paths, floors = t.panel(110, 'test', synthetic_grid())
    assert len(paths) == len(rows) < 45*len(t.METHODS)
    assert len(set((r['point'],r['commands_sha256']) for r in rows)) == len(rows)
    # Distinct physical positions share a single synthetic input command.
    lead = [r for r in rows if t.LEAD in r['aliases']]
    assert len(lead) == 45 and len({r['commands_sha256'] for r in lead}) == 1
    assert all(r['commands_sha256'] == t.command_hash(paths[r['lane']]) for r in rows)
    for method in t.METHODS:
        assert [r['point'] for r in rows if method in r['aliases']] == list(range(1,46))


def test_no_substitution_or_extrapolation(monkeypatch):
    with pytest.raises(ValueError, match='full'):
        t.panel(155, 'test', synthetic_grid())
    with pytest.raises(ValueError, match='full'):
        t.panel(125, 'test', synthetic_grid()[:-1])
    grid = synthetic_grid()
    grid[-1]['solutions'] = grid[0]['solutions']
    with pytest.raises(ValueError, match='distinct'):
        t.panel(125, 'test', grid)
    monkeypatch.setattr(t, 'limits', lambda *args:(-77.496, -165.773))
    grid = synthetic_grid()
    grid[0]['weights'] = [-.1,.1,1.]
    with pytest.raises(ValueError, match='convex'):
        t.panel(125, 'test', grid)
