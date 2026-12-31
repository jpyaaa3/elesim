"""Synthetic physics recorder, sensor, registration and exposure invariants."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_mixed_terrain import audit, impact
from workbench.research.experiments import go2_gen2_mixed_terrain as mixed
from workbench.research.experiments import go2_gen2_mixed_terrain_impacts as events
from workbench.research.experiments import go2_gen2_mixed_terrain_pilot as pilot
from workbench.research.experiments.go2_robust_terrain import Course


def _case(kind="climb"):
    return dict(name="terrain-fixture", n=80, tail=3, key="W", path="D2", boot=True,
                gen2_ideal=True, arm_diagnostics=True,
                gen2_surface=dict(normal=[1., 0.], offset_m=1., before=.75, after=.90),
                gen2_terrain=mixed.profile(kind, "W", 5. if kind == "undulation" else 2.))


def _fixture(c, cut=None):
    course = Course(c["gen2_terrain"])
    steps = cut if cut is not None else c["n"]+c["tail"]
    t = np.arange(steps+1)
    world = np.zeros((steps+1, 5, 3))
    world[:, :, 0] = np.minimum(t, c["n"])[:, None]*.045+[0., .2, .2, -.2, -.2]
    world[:, :, 1] = [0., .12, -.12, .12, -.12]
    h = course.interpolate(world[..., :2])
    world[:, :, 2] = h+[.32, .022, .022, .022, .022]
    rows = np.zeros((steps+1, 59))
    rows[:, 0] = t
    rows[:, 1:4] = world[:, 0]
    rows[:, 3] -= h[:, 0]
    rows[:, 9:14] = [1., 40., 45., 50., 55.]
    feet = world[:, 1:].copy()
    feet[:, :, 2] -= h[:, :1]
    rows[:, 44:56] = feet.reshape(steps+1, 12)
    rows[:c["n"], 56] = .8
    mu = np.where(world[:-1, 1:, 0] >= 1., .90, .75)
    f = np.zeros((steps, 4, 3))
    f[:, :, 2] = rows[1:, 10:14]
    k, i = np.indices((steps, 4)).reshape(2, -1)
    contacts = np.column_stack((k, i, world[k+1, i+1, :2], h[k+1, i+1],
                                f[k, i], mu[k, i]))
    probes = course.interpolate(course.probes)
    level = np.median(h[:, 1:], axis=1)
    level[abs(level) <= .01] = 0.
    knees = world[:, 1:].copy()
    knees[:, :, 0] -= .14
    knee_ground = course.interpolate(knees[..., :2])
    knees[:, :, 2] = knee_ground+.155
    return dict(case=np.asarray(json.dumps(c)), fault=np.asarray("protected" if cut is not None else ""),
                mu=np.full(4, .8), rows=rows, write=np.zeros((steps, 19)), gen2_material=mu,
                gen2_reaction=f, terrain_world=world, terrain_ground=h, terrain_neutral=np.full(4, .022),
                terrain_knee_ground=knee_ground, terrain_knee_world=knees,
                knee_z=knees[:, :, 2].copy(), links=["FL_calf", "FR_calf", "RL_calf", "RR_calf"],
                pos=knees[::4].copy(),
                terrain_grid=course.grid.copy(), terrain_probes=np.stack((probes, probes)),
                terrain_estimate=level[np.maximum(0, t-c.get("delay", 0))],
                terrain_contacts=contacts, terrain_contact_ground=contacts[:, 4].copy())


@pytest.mark.parametrize("kind", ["climb", "descent", "undulation"])
def test_measured_exposure(kind):
    c = _case(kind)
    z = _fixture(c)
    result = audit(z, c)
    assert result["ok"] and result["exposed"] and result["complete"]
    assert min(result["hits"]) > 0 and result["flat_after_release"]
    assert result["contacts"]["point_side_changes"] == 4
    assert result["contacts"]["peak_height_error_mm"] == 0.
    np.testing.assert_allclose(result["knee"]["minimum_mm"], [155.]*4)
    assert not result["knee"]["front_under_150mm_ticks"]


def test_new_training_needs_exact_knee_ground():
    c = dict(_case("undulation"), gen2_deadline="train1")
    z = _fixture(c)
    assert audit(z, c)["knee"]["measured"]
    z["terrain_knee_ground"] = z["terrain_ground"][:, 1:]
    with pytest.raises(ValueError, match="under measured knee"):
        audit(z, c)
    del z["terrain_knee_ground"], z["terrain_knee_world"]
    with pytest.raises(ValueError, match="missing terrain knee"):
        audit(z, c)
    prior = _case()
    z = _fixture(prior)
    del z["terrain_knee_ground"], z["terrain_knee_world"]
    assert audit(z, prior)["knee"] == dict(measured=False)


def test_fault_prefix_is_not_an_exposure():
    c = _case()
    report = audit(_fixture(c, 4), c)
    assert report["ok"] and not report["complete"] and not report["exposed"]
    assert "terrain_missing_contact" in report["coverage_errors"]


def test_clock_and_independent_readbacks():
    c = _case()
    del c["gen2_ideal"]
    c.update(domain="gen2-arm", dynamic=True, gen2_probe={}, delay=2)
    z = _fixture(c)
    assert audit(z, c)["exposed"]
    for field, index in (("terrain_contacts", (0, 8)), ("terrain_contacts", (0, 4)),
                         ("terrain_contacts", (0, 6)), ("terrain_contact_ground", 6),
                         ("terrain_estimate", 20), ("terrain_grid", (7, 9)),
                         ("gen2_material", (5, 1)), ("gen2_reaction", (4, 1, 2)),
                         ("terrain_knee_world", (24, 1, 2)), ("pos", (5, 2, 1))):
        altered = deepcopy(z)
        altered[field][index] += .1
        with pytest.raises(ValueError):
            audit(altered, c)


def test_signed_contacts_and_same_floor():
    c = _case()
    ab = SimpleNamespace()
    run = mixed.setup(ab, [c, c], True)
    run.floor, run.steps, run.contacts = object(), 0, []
    def contacts(**kwargs):
        assert kwargs == dict(with_entity=run.floor, is_padded=True)
        return dict(valid_mask=[True, True, False], link_a=[1, 0, 0], link_b=[0, 2, 2],
                    force_a=[[1., 2., 3.], [1., 2., -4.], [0., 0., 6.]],
                    position=np.zeros((3, 3)))
    trace = SimpleNamespace(force=[None], material=[[.75, .9]],
                            links=[SimpleNamespace(idx=1), SimpleNamespace(idx=2)])
    run.capture(0, SimpleNamespace(get_contacts=contacts), trace)
    assert np.array_equal(np.array(run.contacts)[:, 5:], [[1., 2., 3., .75], [-1., -2., 4., .9]])
    with pytest.raises(ValueError):
        run.capture(0, None, trace)
    for other in (_case("descent"), dict(c, suite="E3"), dict(c, physical={}), dict(c, gen2_ideal=False)):
        with pytest.raises(ValueError):
            mixed.setup(ab, [c, other], True)
    with pytest.raises(ValueError):
        mixed.overlay("different trial")


def test_distinct_replay_roles(monkeypatch):
    original = dict(_case(), key="WQ", n=514, tail=300, seed=226101,
                    gen2_surface=dict(normal=[1., 0.], offset_m=0., before=.762425, after=.762425))
    del original["gen2_terrain"]
    rows = [dict(original, name=name+"-source") for name in pilot.WEIGHTS]
    monkeypatch.setattr(pilot.phase, "expand", lambda *a, **kw: rows)
    monkeypatch.setattr(pilot.phase, "check_panel", lambda data, **kw: data == rows or pytest.fail())
    panel = pilot.expand([], {}, batch="climb")
    pilot.check_panel(panel)
    assert len({row["name"] for row in panel}) == 6
    assert all(row["key"] == "W" for row in panel)
    for invalid in (panel[1:], list(reversed(panel)), [*panel[:-1], dict(panel[-1], key="WQ")]):
        with pytest.raises(ValueError):
            pilot.check_panel(invalid)
    panel[1]["gen2_impacts"]["events"][0]["start"] += 1
    with pytest.raises(ValueError):
        pilot.check_panel(panel)


def test_seeded_new_impact_geometry_and_early_stop():
    c = dict(_case(), n=480, tail=300, seed=226101, key="WE",
             gen2_probe=dict(q=np.zeros((401, 4)).tolist(), half_ticks=200))
    train = [events.wrap_impacts(dict(c, seed=seed, key=key))["events"][0]
             for seed, keys in events._TRAIN.items() for key in keys]
    public = [events.public_impacts(c, i)["events"][0] for i in range(16)]
    for group in (train, public[:8], public[8:]):
        assert {x["region"] for x in group} == set(events.REGIONS)
        assert max(x["impulse_ns"] for x in group) == .9
    assert len({tuple(e["point_local_m"]) for e in train+public}) == 24
    c.update(gen2_impacts=events.wrap_impacts(c), key="W")
    z = _fixture(c, 4)
    z.update(g2_wrench="[]", g2_motion=np.column_stack((np.arange(4), np.zeros((4, 2)))))
    for name in ("g2_impact_pose", "g2_onset_poses", "g2_applied", "g2_origin", "g2_cleared"):
        z[name] = np.zeros(0)
    report = impact(z, c)
    assert report["ok"] and not report["complete"] and not report["exposed"]
    z["g2_applied"] = np.ones((1, 5, 6))
    with pytest.raises(ValueError):
        impact(z, c)


def test_opposed_contacts_validate_signed_force_and_device_load_separately():
    from workbench.research.analysis.go2_gen2_surface import _trace
    c = _case()
    z = _fixture(c)
    data = np.insert(z['terrain_contacts'], 0, z['terrain_contacts'][0], axis=0)
    data[:2, 5:8] = [[1., 0., 12.], [-1., 0., -9.]]
    z['terrain_contacts'] = data
    z['terrain_contact_ground'] = data[:,4].copy()
    z['gen2_reaction'][0,0] = [0.,0.,3.]
    z['rows'][1,10] = 21.
    assert not _trace(z,c).loaded[0,0]
    assert audit(z,c)['exposed']
    for key,index in [('gen2_reaction',(0,0,2)),('rows',(1,10)),('terrain_contacts',(0,5))]:
        changed = deepcopy(z)
        changed[key][index] += 1.
        with pytest.raises(ValueError):
            _trace(changed,c)
    z['rows'][1,10] = 3.
    with pytest.raises(ValueError, match="post-step load"):
        _trace(z,c)


def test_float32_knee_conversion_matches_meter_report():
    c = _case()
    z = _fixture(c)
    for key in ('terrain_knee_world','terrain_knee_ground','knee_z','pos'):
        z[key] = z[key].astype(np.float32)
    z['terrain_knee_world'][:,:,2] += np.float32(.001234)
    z['knee_z'] = z['terrain_knee_world'][:,:,2].copy()
    z['pos'] = z['terrain_knee_world'][::4].copy()
    expected = np.asarray((z['knee_z']-z['terrain_knee_ground']).min(axis=0).tolist())*1000.
    np.testing.assert_array_equal(audit(z,c)['knee']['minimum_mm'],expected)
