"""Synthetic packets test aggregation and provenance, without solving any MPPI."""
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_teacher96_forces as audit


INVENTORY = (Path(__file__).resolve().parents[3]/"evidence/curated/planning"
             /"go2_wrench_map/teacher96_inventory.csv")


def _fixture(rec, n=3):
    meta = dict(rank=int(rec["rank"]), schema="teacher96.offline_grf.v1", applied=False,
                inventory_sha256=audit.INVENTORY, source_sha256=rec["sha256"],
                budgets=audit.BUDGETS, scorer="xla", mu=.55, legs=["FL", "FR", "RL", "RR"],
                backend="cpu", jax="synthetic", device_kind="test", cap_n=180., horizon=12,
                dt=.02, full_queries=10, limit_queries=n, runner_sha256="test",
                optimizer_sha256="test", solver_sha256="test", model="mock", support="mock",
                motors="mock", force="mock")
    d = {k: np.zeros((n, *shape)) for k, shape in audit.SHAPES.items()}
    d.update(metadata=json.dumps(meta), tick=int(rec["local_begin"])+8*np.arange(n),
             phase=np.full(n, "walk", dtype="<U10"),
             status=np.full((n, 2), "finite", dtype="<U32"), valid=np.ones((n, 2), bool))
    d["key"][:] = [0, 42]
    d["contacts"][:] = d["loads"][:] = 1.
    d["physical_mu"][:] = .8
    d["mass_kg"][:] = 20.
    d["motor_limits"][:] = 23.
    d["cost"][:] = [10., 8.]
    d["finite_fraction"][:] = .5
    d["finite_fraction"][:, 0, 2:] = np.nan
    d["first"][..., 2] = d["forces"][..., 2] = 10.
    d["cone_excess_n"][:] = -5.5
    return d


def _save(path, data):
    path.mkdir(exist_ok=True)
    rank = json.loads(data["metadata"])["rank"]
    np.savez_compressed(path/f"rank-{rank:03d}.npz", **data)
    return path


def _skip(d, i, j, status):
    d["status"][i, j] = status
    d["valid"][i, j] = False
    d["cost"][i, j] = np.inf
    for key in ("first", "forces", "cone_excess_n"):
        d[key][i, j] = np.nan
    if status == "insufficient_support":
        d["contacts"][i, :, 1:] = d["loads"][i, :, 1:] = 0.
        d["finite_fraction"][i, j] = np.nan


def test_pairing_keeps_support_skips_and_cone_as_separate_diagnostics(tmp_path):
    registry = audit.inventory(INVENTORY)
    d = _fixture(registry[5], n=6)
    _skip(d, 1, 0, "no_finite_trajectory")
    _skip(d, 2, 1, "no_finite_trajectory")
    for j in (0, 1):
        _skip(d, 4, j, "insufficient_support")
    d["cost"][3] = [10., 11.]
    d["cost"][5] = [0., 0.]
    d["phase"][5] = "decel"
    # Inside each independent axis bound but outside the Euclidean cone.
    d["first"][0, 1, 0, :2] = d["forces"][0, 1, 0, 0, :2] = 5.
    d["cone_excess_n"][0, 1] = np.sqrt(50.)-5.5
    result = audit.analyze([_save(tmp_path, d)], registry)
    s = result["summary"]
    a = s["unique"]
    assert (a["queries"], a["attempted"], a["paired"], a["relative_pairs"]) == (6, 5, 3, 2)
    assert (a["high_lower"], a["high_higher"], a["equal"]) == (1, 1, 1)
    assert (a["low_only"], a["high_only"], a["min_support"]) == (1, 1, 1)
    assert a["paired_drop_pct_median"] == 5.
    assert a["high_cone_n_exceeded"] == a["high_first_cone_n_exceeded"] == 1
    assert a["high_first_physical_cone_n_exceeded"] == 0
    assert a["both_within_cone_n"] == 2 and a["high_valid"] == 4
    assert s["descriptive_bootstrap_p025_p975_pct"] is None
    assert s["prefix_ranks"] == [5] and len(s["missing_ranks"]) == 95
    assert [r["phase"] for r in result["phases"]] == ["decel", "walk"]
    assert s["exact_event_queries"] == 1


def test_repeated_seed_overlap_is_not_an_independent_sample(tmp_path):
    registry = audit.inventory(INVENTORY)
    registry[6] = {**registry[5], "rank": "6"}
    orig = _save(tmp_path/"run", _fixture(registry[5]))
    _save(orig, _fixture(registry[6]))
    second = _fixture(registry[5], n=2)
    second["cost"][1, 1] = 12.
    repeat = _save(tmp_path/"repeat", second)
    s = audit.analyze([orig, repeat], registry)["summary"]
    assert [s[k]["queries"] for k in ("raw", "rank_appearances", "unique")] == [8, 6, 3]
    assert (s["same_rank_repeats"], s["overlapping_ticks"], s["sources"]) == (2, 3, 1)
    assert s["repeated_state_output_disagreements"] == 1
    assert s["excluding_disagreements"]["paired"] == 2
    assert s["unique"]["high_lower"] == 3
    assert s["raw"]["high_higher"] == 1
    second["rpy"][0, 2] = .01
    _save(repeat, second)
    with pytest.raises(ValueError, match="different packets"):
        audit.analyze([orig, repeat], registry)


@pytest.mark.parametrize("field,error", [
    ("warm_start", "warm start"), ("key", "seed"), ("first", "finite solution"),
    ("motor_offsets", "force/motor"), ("valid", "validity"), ("cone_excess_n", "cone"),
    ("loads", "support"), ("tick", "clock")])
def test_corrupt_packets_fail_closed(tmp_path, field, error):
    registry = audit.inventory(INVENTORY)
    d = _fixture(registry[5])
    d[field].flat[0] = 0 if field == "valid" else 99
    with pytest.raises(ValueError, match=error):
        audit.analyze([_save(tmp_path, d)], registry)


def test_cli_balances_source_medians_and_keeps_existing_results(tmp_path):
    registry = audit.inventory(INVENTORY)
    data = _save(tmp_path/"src", _fixture(registry[5], n=6))
    d = _fixture(registry[2], n=1)
    d["cost"][0] = [10., 11.]
    _save(data, d)
    out = tmp_path/"report"
    args = ["--results", str(data), "--inventory", str(INVENTORY), "--out", str(out)]
    audit.main(args)
    summary = json.loads((out/"summary.json").read_text())
    assert summary["unique"]["paired_drop_pct_median"] == 20.
    assert summary["source_balanced_median_pct"] == 5.
    assert summary["descriptive_bootstrap_p025_p975_pct"] == [-10., 20.]
    assert not summary["applied"]
    assert len((out/"ranks.csv").read_text().splitlines()) == 97
    with pytest.raises(SystemExit):
        audit.main(args)


def test_float64_rescore_uses_selected_trajectory_without_recorded_cost():
    d = _fixture(audit.inventory(INVENTORY)[5], n=1)
    d["inertia_body"][0] = np.eye(3)
    d["origin_world"][0] = d["ref_position"][0] = [2., -1., .3]
    corners = np.array([[.15, .08, 0.], [.15, -.08, 0.], [-.15, .08, 0.], [-.15, -.08, 0.]])
    d["hip_offsets_com_body"][0] = corners
    d["feet_world"][0] = corners + [2., -1., 0.]
    d["forces"][..., 2] = 20.*9.81/4
    # Equal/opposite in-line components change only the effort penalty.
    d["forces"][0, 1, :, 0, 1] = 2.
    d["forces"][0, 1, :, 1, 1] = -2.
    d["cost"][:] = 1.e8
    np.testing.assert_allclose(audit.rescore(d), [[0., 12*.02*2*4*.001]], atol=1.e-12)
