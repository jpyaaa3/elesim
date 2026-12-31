"""No solver, GPU or held-out data needed for replay verifier tests."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_teacher96_compare as compare


def trace():
    ticks = 8
    z = dict(robust_policy_raw=np.zeros((ticks, 12)), robust_targets=np.zeros((ticks, 50)),
             robust_feedback=np.zeros((ticks, 52)), robust_phase=np.full(ticks, "walk"),
             write=np.zeros((ticks, 19)), teacher_action=np.zeros((ticks, 9)),
             teacher_support=np.ones((ticks, 4), dtype=bool), teacher_active=np.zeros(ticks, dtype=bool),
             teacher_request=np.zeros((ticks, 12)))
    z["robust_feedback"][:, 12:16] = 20.
    z["teacher_action"][2, 0] = 1.
    z["teacher_active"][2] = True
    z["teacher_request"][2, 0] = .006
    z["robust_targets"][2:4, 14] = .006
    return z


def test_online_projection_held_without_mutating_nominal_request():
    z = trace()
    combined, audit = compare._effective(z, 2, 3)
    assert audit["active_updates"] == 1 and audit["first_active"] == 2
    assert not z["robust_targets"][:, 2:14].any() and not z["robust_policy_raw"].any()
    assert not z["teacher_request"][3].any()
    assert np.array_equal(combined["robust_policy_raw"], combined["robust_targets"][:, 2:14])
    assert np.array_equal(combined["robust_policy_raw"][:, 0], [0, 0, .006, .006, 0, 0, 0, 0])


@pytest.mark.parametrize(("field", "at", "value", "reason"), [
    ("teacher_action", (2, 8), .5, "force-only"),
    ("teacher_action", (2, 1), -4.2, "force-only"),
    ("teacher_active", 3, True, "outside window"),
    ("teacher_request", (3, 0), .006, "outside window"),
    ("teacher_action", (4, 0), 1., "outside window"),
    ("teacher_action", (2, 0), 0., "unrequested"),
    ("teacher_support", (2, 0), False, "unconfirmed"),
    ("robust_feedback", (1, 12), 4., "unconfirmed"),
    ("robust_targets", (3, 14), .001, "held delta"),
    ("robust_targets", (2, 14), .016, "projection"),
    ("robust_targets", (2, 2), .006, "nominal"),
    ("teacher_active", 2, False, "activity"),
])
def test_bad_tapes_do_not_reach_scorer(field, at, value, reason):
    z = trace()
    z[field][at] = value
    with pytest.raises(ValueError, match=reason):
        compare._effective(z, 2, 4)


def test_held_residual_slews_after_brief_intervention():
    z = trace()
    z["teacher_action"][4, 0] = 1.
    z["teacher_request"][4, 0] = .015
    z["teacher_active"][4] = True
    z["robust_targets"][4:6, 14] = .015
    z["robust_targets"][6:, 14] = .015-.01
    _, audit = compare._effective(z, 2, 5)
    assert audit["active_updates"] == 2
    z["robust_targets"][6:, 14] = .015
    with pytest.raises(ValueError, match="projection"):
        compare._effective(z, 2, 5)


def test_odd_command_change_invalidates_plan_and_rechecks_at_even_tick(tmp_path):
    path = tmp_path/"high.json"
    z = trace()
    z["robust_feedback"][3:, 0] = .8
    packet = dict(k=2, status="finite", forces=np.zeros((12, 4, 3)).tolist(),
                  loads=np.ones((12, 4)).tolist(), fraction=[.5]*8, cost=3.5)
    path.write_text(json.dumps([packet]))
    with pytest.raises(ValueError, match="missing query at tick 4"):
        compare._decision_trace(path, "high", z, 2, 8)
    path.write_text(json.dumps([packet, dict(k=4, status="no_finite_trajectory")]))
    out = compare._decision_trace(path, "high", z, 2, 8)
    assert out["queries"] == 2 and out["status"]["finite"] == 1
    with pytest.raises(ValueError, match="wrong solver payload"):
        compare._decision_trace(path, "low", z, 2, 8)
    z["teacher_action"][6, 0] = -.5
    with pytest.raises(ValueError, match="without finite plan"):
        compare._decision_trace(path, "high", z, 2, 8)


def test_release_frame_side_drift_distinct_from_euclidean_distance_and_yaw_wrap():
    rows = np.zeros((4, 59))
    rows[0, 56] = .8
    rows[:, 10:14] = 20.
    rows[:, 6] = [179., 179., -180., -179.]
    rows[2:, 1:3] = [[-.003, -.004], [-.003, -.004]]
    rows[2:, 44] = .008
    roll = [np.zeros((4, 2)) for _ in compare.pad.FEET]
    roll[0][2:, 0] = 6.
    result = compare._brake(rows, roll, 1, 3)
    assert result["stop_peak_mm"] == pytest.approx(5.)
    assert result["yaw_deg"] == pytest.approx(2.)
    assert 4 < result["lateral_end_mm"] < 4.1
    assert result["stance_center_mm"] == pytest.approx(8.)
    assert result["rolling_residual_mm"] == pytest.approx(2.)
    assert compare._brake(rows[:2], roll, 1, 3) is None
    assert not compare._brake(rows[:3], roll, 1, 3)["complete"]


def test_success_and_counterexamples_require_physical_replay():
    trial = dict(prefix_equal=True, replay_equal=True, passed=True, preexisting_violations=[],
                 active_updates=1, motor=dict(first=2))
    base = dict(passed=False)
    assert compare._label(base, trial) == "recovered"
    assert compare._label(dict(passed=True), trial) == "retained"
    assert compare._label(base, dict(trial, prefix_equal=False)) == "unverified"
    assert compare._label(base, dict(trial, replay_equal=False)) == "unverified"
    assert compare._label(base, dict(trial, motor=dict(first=None))) == "no_effect"
    assert compare._label(base, dict(trial, passed=False, preexisting_violations=[{}])) == "failed_before_window"
    assert compare._label(dict(passed=True), dict(trial, passed=False)) == "lost"


def test_missing_trial_or_parent_and_invalid_payload_are_local(tmp_path):
    assert compare._branch(tmp_path, "high", None, None, 2, 4) == dict(status="missing")
    report = compare.compare(tmp_path, compare_inventory(), tmp_path, [2, 5])
    assert not report["train"] and not report["promote"] and not report["teacher_certified"]
    assert report["summary"]["status"] == {"invalid": 2}


def compare_inventory():
    from workbench.research.analysis.go2_teacher96_catalog import MAP
    return MAP/"teacher96_inventory.csv"


@pytest.mark.parametrize(("tick", "expected"), [(2, "failed_before_window"),
                                                (4, "failed_before_motor"), (5, "unresolved")])
def test_violation_at_first_write_is_still_parent_history(tick, expected):
    violations = [dict(tick=tick, gate="balance", reason="tilt")]
    base = dict(passed=False, violations=violations)
    trial = dict(base, prefix_equal=True, replay_equal=True, active_updates=1, motor=dict(first=4),
                 preexisting_violations=violations if tick <= 2 else [])
    trial.update(compare._causal(base, trial, 2))
    assert trial["first_possible_response"] == 5
    assert compare._label(base, trial) == expected
    if tick <= 4:
        changed = dict(trial, passed=True, violations=[], preexisting_violations=[])
        changed.update(compare._causal(base, changed, 2))
        assert compare._label(base, changed) == "unverified"


def test_transition_window_uses_delivered_commands_only():
    cmd=np.array([[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,-1],[-1,0,-1],[0,0,0]])
    assert compare.transition_window(cmd)==(3,5)
    cmd[2]=0
    assert compare.transition_window(cmd)==(3,5)
    with pytest.raises(ValueError):
        compare.transition_window(cmd[:-1])


def test_refinement_ledger_replays_sampling_order_and_winner():
    refine = compare._refine_module()
    seed = np.zeros((3, 6))
    records = []

    def candidate(generation, i, knots):
        loss = float(np.square(knots-.1).sum())
        records.append(dict(generation=generation, i=i, knots=knots.tolist(),
                            terms={"tracking":loss}, active=int(knots.any()), sha256="b"*64))
        return loss

    objective, knots, generation, index = refine.search(seed, candidate)
    terms = records[0]["terms"]
    winner = compare._audit_search(refine, records, seed, terms)
    assert winner == dict(objective=objective, winner=[generation, index], knots=knots.tolist())
    with pytest.raises(ValueError, match="incomplete"):
        compare._audit_search(refine, records[:-1], seed, terms)
    records[2]["knots"][0][1] += .1
    with pytest.raises(ValueError, match="inconsistent"):
        compare._audit_search(refine, records, seed, terms)


def test_refinement_odd_tick_contact_loss_cancels_all_later_actions():
    refine = compare._refine_module()
    b, n = refine.BEGIN, refine.BEGIN+8
    obs = np.zeros((n, 52))
    obs[:, 12:16] = 20.
    obs[b+3, 15] = 0.
    support = np.ones((n, 4), dtype=bool)
    support[b+3:b+5, 3] = False
    knots = np.ones((3, 6))
    z = dict(robust_feedback=obs, robust_phase=np.full(n, "walk"), teacher_support=support,
             teacher_action=np.zeros((n, 9)), teacher_active=np.zeros(n, dtype=bool))
    z["teacher_action"][b:b+3] = refine.commands(knots)[:3]
    z["teacher_active"][b:b+3:2] = True
    assert compare._deployment(refine, z, knots) == dict(cancel=b+3, applied=2)
    z["teacher_action"][b+6] = refine.commands(knots)[6]
    with pytest.raises(ValueError, match="cancellation"):
        compare._deployment(refine, z, knots)


def test_missing_receipt_does_not_certify_partial_refinement(tmp_path, monkeypatch):
    folder = tmp_path/"024"
    folder.mkdir()
    (folder/"search.jsonl").write_text('{"terms": null}\n{"terms":')
    monkeypatch.setattr(compare._refine_module(), "score", lambda p: {"tracking":1.})
    partial = compare._refinement(folder, None, {}, None, "action", None)
    assert partial["status"] == "partial" and partial["samples"] == 1
    report = compare.compare(tmp_path, compare_inventory(), tmp_path)
    assert report["study"] == "refinement" and report["summary"]["ranks"] == 1
    row, = compare._table(report["records"][0])
    assert row["rank"] == 24 and row["error"]


def test_refinement_auto_receipt_separates_search_and_deployment(tmp_path, monkeypatch):
    refine = compare._refine_module()
    seed = np.zeros((3, 6))
    with (tmp_path/"search.jsonl").open("w") as f:
        def candidate(generation, i, knots):
            loss = .8 if knots.any() else 1.
            record = dict(generation=generation, i=i, knots=knots.tolist(), terms=dict(tracking=loss),
                          active=int(knots.any()), sha256="a"*64)
            print(json.dumps(record), file=f)
            return loss
        cost, knots, gen, ix = refine.search(seed, candidate)
    stats = dict(mode="action", samples=99, objective=cost, seed=seed.tolist(), winner=[gen, ix],
                 knots=knots.tolist(), begin=448, applied=2, cancel=451, physical_replays=True, matched=True)
    receipt = tmp_path/"receipt.json"
    receipt.write_text(json.dumps(dict(accepted=True, scope="one action-space query", training=False,
                                       promote=False, refinement=stats)))
    monkeypatch.setattr(compare, "_data", lambda p: (1.2, "a"*64))
    monkeypatch.setattr(refine, "score", lambda z: {"tracking":z})
    monkeypatch.setattr(compare, "_deployment", lambda *args: dict(applied=2, cancel=451))
    result = compare._refinement(tmp_path, 1., {}, None, None, receipt)
    assert result["status"] == "audited" and result["mode"] == "action"
    assert result["search_objective"] < result["parent_objective"] < result["deployed_objective"]
    with pytest.raises(ValueError, match="wrong refinement"):
        compare._refinement(tmp_path, 1., {}, None, "high", receipt)


def test_replay_alone_is_reported_as_partial(tmp_path):
    (tmp_path/"low-replay.npz").touch()
    outcome = compare._branch(tmp_path, "low", None, None, 2, 4)
    assert outcome == dict(status="partial", error="missing low.npz")


def test_malformed_replay_preserves_t_metrics_but_cannot_promote(tmp_path, monkeypatch):
    np.savez(tmp_path/"action.npz", data=[1])
    (tmp_path/"action-replay.npz").write_bytes(b"bad")
    monkeypatch.setattr(compare, "_evaluate", lambda *args: dict(violations=[], passed=True))
    monkeypatch.setattr(compare, "_delta", lambda *args: {})
    outcome = compare._branch(tmp_path, "action", None, dict(violations=[]), 2, 4)
    assert outcome["status"] == "invalid" and outcome["local_result"] == "unverified"
    assert outcome["passed"] and "replay_error" in outcome


def test_changed_parent_never_transfers_local_success_to_archive(tmp_path, monkeypatch):
    folder = tmp_path/"005"
    folder.mkdir()
    np.savez(folder/"P.npz", data=[1])
    monkeypatch.setattr(compare, "_evaluate", lambda *a: dict(changed_from_original=["trajectory"]))
    monkeypatch.setattr(compare, "_metrics", lambda *a: {})
    monkeypatch.setattr(compare, "_branch", lambda *a: dict(status="compared", local_result="recovered"))
    row = dict(rank=5, sha256="a"*64, event="switch", tick=3, local_begin=2, local_end_exclusive=4)
    record = compare._rank(row, tmp_path, dict(case="{}"), {})
    assert record["status"] == "drift"
    assert record["high"]["local_result"] == "recovered"
    assert record["high"]["archive_result"] == "unverified"
