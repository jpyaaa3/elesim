"""Synthetic reference clocks exercise registration only, never force delivery."""
from collections import Counter
import json
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.experiments.go2_gen2_impact import REGIONS, parse_plan
from workbench.research.support import go2_gen2_impact_panel as panel


@pytest.mark.parametrize("seed", [0, 73, panel.PANEL_SEED])
def test_paired_phases_contact_sites_and_force_strata(seed):
    rows = panel.allocations(seed)
    assert rows == panel.allocations(seed) and len(rows) == 16
    assert len({r.point_seed for r in rows}) == 16
    assert {r.region for r in rows} == set(REGIONS)
    assert sorted(Counter(r.region for r in rows).values()) == [2, 2, 3, 3, 3, 3]
    for field, labels in (("key", panel.KEYS), ("phase", panel.PHASES), ("region", REGIONS)):
        for name in labels:
            group = [r for r in rows if getattr(r, field) == name]
            assert {r.route for r in group} == {0, 1}
            assert {r.side for r in group} == {"left", "right"}
            assert {r.spherical for r in group} == {True, False}
            if field == "key":
                a, b = group
                assert a.phase != b.phase and a.region != b.region
                assert (np.array(a.vector[:2])*b.vector[:2] < 0).all()
            if field == "phase":
                assert {r.key[0] for r in group} == set("WSAD")
                assert sum(r.key[1] == "Q" for r in group) == 2
                assert sum(r.side == "left" for r in group) == sum(r.spherical for r in group) == 2
                assert len({r.region for r in group}) == 4
                assert len({(r.vector[0] > 0, r.vector[1] > 0) for r in group}) == 4
                assert {r.vector[2] > 0 for r in group if r.spherical} == {True, False}
    for sphere in (False, True):
        vectors = np.array([r.vector for r in rows if r.spherical == sphere])
        assert vectors.shape == (8, 3)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.)
        azimuth = np.arctan2(vectors[:, 1], vectors[:, 0]) % (2*np.pi)
        assert sorted((azimuth*4/np.pi).astype(int)) == list(range(8))
        if sphere:
            assert sorted(((vectors[:, 2]+1)*4).astype(int)) == list(range(8))
        else:
            assert not vectors[:, 2].any()


def _prior(draw, n):
    ticks = n+300
    base = dict(key=draw.key, n=n, tail=300, path="D2", split="open", name=f"{draw.key}-{draw.route}")
    rows = np.zeros((ticks+1, 59))
    rows[:, 0] = np.arange(ticks+1)
    rows[:201, 10:14] = [90, 0, 0, 100]
    rows[201:, 10:14] = [0, 85, 110, 0]
    rows[:, 56:] = commanded(base, ticks)
    trace = np.zeros((ticks, 39))
    trace[:n+1, 0] = .8
    costs = np.zeros((ticks, 4))
    costs[::2, 0] = .1
    writes = np.zeros((ticks, 19))
    writes[:, 0] = 1.
    pos = np.zeros((ticks//4+1, 1, 3))
    q = np.tile([1., 0., 0., 0.], (len(pos), 1, 1))
    prior = dict(rows=rows, trace=trace, entry=n+20, write=writes, timing=costs, links=["base"],
                 pos=pos, quat=q, stages=np.repeat(["cts", "zero", "transfer"], [n, 20, 281]), fault="")
    if draw.phase == "arm":
        target = np.zeros((ticks, 4))
        target[:, 0] = .0002*np.minimum(np.arange(ticks), n)
        base.update(dynamic=True, gen2_probe=dict(q=target.tolist()))
        prior.update(arm_target=target, arm_measured=np.repeat(target, [1, 1, 5, 5], axis=1),
                     g2_motion=np.ones((ticks, 3)), arm_tracking_ok=True)
    return dict(prior, case=json.dumps(base))


@pytest.fixture
def references():
    return {(d.key, d.route): _prior(d, 350+2*i) for i, d in enumerate(panel.allocations())}


@pytest.fixture
def mesh():
    # The live mesh and readback have separate tests. Check that points and
    # side choices are shared across intensities and rechecked before export.
    def point(region, rng, *, side):
        y = (.05 + .01*rng.random()) * (1 if side == "left" else -1)
        return dict(region=region, link="base", point_local_m=[.01, y, 0.], outward_local=[1., 0., 0.])

    with patch.object(panel, "Surface") as surface:
        surface.return_value.sample.side_effect = point
        yield surface.return_value


def test_one_public_registration_for_both_policy_seeds(references, mesh):
    result = panel.schedule_panel(references, "model")
    assert result == panel.schedule_panel(dict(reversed(list(references.items()))), "model")
    json.dumps(result, allow_nan=False)
    assert result["policy_seeds"] == list(panel.SEEDS) and result["panel_seed"] not in panel.SEEDS
    assert not any(result[k] for k in ("training", "promote", "verified_live"))
    assert mesh.sample.call_count == 32 and mesh.exposure.call_count == 96
    assert len(result["slots"]) == 16
    for row in result["slots"]:
        ref = references[row["key"], row["route"]]
        assert not row["verified_live"] and "gen2_impacts" not in json.loads(ref["case"])
        assert row["onset"] % 4 == 0 and len(row["reference_case_sha256"]) == 64
        assert row["reference_trace_sha256"] == panel._history(ref)
        assert [p["impulse_ns"] for p in row["levels"]] == [.9, 1.4, 2.]
        assert [p["effective_ticks"] for p in row["levels"]] == [5, 6, 8]
        assert len({p["scene"] for p in row["levels"]}) == 3
        for level in row["levels"]:
            assert level["trace"] == dict(level["plain"], trace_substeps=True)
            assert not level["plain"]["trace_substeps"]
            (event,), ((forces, deadline),) = parse_plan(level["plain"], len(ref["write"]))
            assert event.start == row["onset"] and event.requested_ticks == 5
            assert event.point_local_m == row["point"]["point_local_m"]
            assert event.direction_world == list(row["vector"])
            assert deadline == level["recovery_end"] == event.start + len(forces) + 50
            assert np.linalg.norm(forces, axis=1).max() == pytest.approx(level["target_peak_n"])
            assert level["target_peak_n"] <= 40.
            np.testing.assert_allclose(forces.sum(axis=0)*.01, np.array(row["vector"])*level["impulse_ns"])
            if row["phase"] == "transfer":
                assert event.start <= 201 < event.start+len(forces)
            if row["phase"] == "brake":
                assert event.start <= len(ref["write"])-298 < event.start+len(forces)


@pytest.mark.parametrize("seed", [*panel.SEEDS, True, -1])
def test_no_training_seeds(seed):
    with pytest.raises(ValueError, match="public"):
        panel.allocations(seed)


@pytest.mark.parametrize("defect", ["missing", "wrong_key", "clock", "training", "prior_force",
                                    "no_motion", "no_servo", "occluded", "duplicated"])
def test_fail_closed_on_missing_or_mixed_reference(references, mesh, defect):
    slot = next(d for d in panel.allocations() if d.phase == "arm")
    key = slot.key, slot.route
    ref = references[key]
    case = json.loads(ref["case"])
    if defect == "missing":
        del references[key]
    elif defect == "wrong_key":
        case["key"] = "W"
    elif defect == "clock":
        ref["rows"][12, 0] += 1
    elif defect == "training":
        case["train_block"] = 0
    elif defect == "prior_force":
        case["gen2_impacts"] = {}
    elif defect == "no_motion":
        ref["arm_measured"][:] = 0.
    elif defect == "no_servo":
        ref["g2_motion"][::4, 1] = 0.
    elif defect == "occluded":
        mesh.exposure.side_effect = ValueError("occluded")
    else:
        references[slot.key, 1-slot.route] = ref
    ref["case"] = json.dumps(case)
    with pytest.raises(ValueError):
        panel.schedule_panel(references, "model")
