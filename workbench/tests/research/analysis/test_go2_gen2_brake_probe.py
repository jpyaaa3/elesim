import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_brake_probe import NAMES, PUBLIC, _low_support, _score, summarize


def pair():
    raw = dict(criteria_version=2, profile="random", release=423, ticks=723, fault="",
               status="FAIL", violations=[(624, "home100")], independent=True, solver_free=True)
    stop = dict(profile="random", release=423, ticks=723, fault="", complete=True,
                strict=dict(ok=False), functional=dict(ok=True), first_excess_tick=None,
                final_writer=dict(owner=2, non_single=dict(ticks=0)))
    for key in ("recovery", "reposition", "low_body", "support_loss"):
        stop[key] = dict(ticks=0)
    return raw, stop


def test_functional_stop_never_promotes_a_missed_stand():
    result = _score(*pair())
    assert result["functional_pass"] and not result["strict_pass"]


@pytest.mark.parametrize("cause", ["tilt", "writer", "tracking", "recovery", "support_loss",
                                   "early_termination", "body_height", "solver_dependence"])
def test_later_violation_is_not_hidden_by_stand(cause):
    raw, stop = pair()
    raw["violations"].append((700, cause))
    result = _score(raw, stop)
    assert not result["functional_pass"] and result["other_reasons"] == [cause]


@pytest.mark.parametrize("edit", [dict(complete=False), dict(first_excess_tick=671),
                                  dict(final_writer=None), dict(support_loss=dict(ticks=1))])
def test_missing_or_conflicting_safety_evidence(edit):
    raw, stop = pair()
    assert not _score(raw, dict(stop, **edit))["functional_pass"]


def test_two_seeds_are_two_measurements_of_one_scene():
    records = {k:dict(identity="same", public_sha256=PUBLIC[k.split("-", 1)[1]], sha256=k, functional_pass=True,
                      strict_pass=False) for k in NAMES}
    report = summarize(records)
    assert report["public_arm_paths"] == 2 and report["collect_controls"]
    assert report["strict_pass"] == 0 and report["promote"] is False
    records[sorted(records)[0]]["functional_pass"] = False
    assert not summarize(records)["collect_controls"]
    first, second = sorted(records)[:2]
    for field in ("sha256", "public_sha256"):
        with pytest.raises(ValueError):
            summarize({**records, first:{**records[first], field:records[second][field]}})
    records[sorted(records)[0]]["identity"] = "different"
    with pytest.raises(ValueError):
        summarize(records)
    records.pop(sorted(records)[0])
    with pytest.raises(ValueError):
        summarize(records)


def test_hind_load_episodes_start_at_first_response_and_include_last_tick():
    rows = np.zeros((8, 59))
    rows[:, 12:14] = 5.
    rows[[2, 4], 12] = 5.01
    assert _low_support(rows) == dict(first_hind_low=1, hind_low_ticks=6, longest_hind_low=3)
    assert _low_support(rows[:0]) == dict(first_hind_low=None, hind_low_ticks=0, longest_hind_low=0)


def test_stop_during_restart_is_not_a_final_pose_error():
    raw, stop = pair()
    raw["violations"].append((210, "stand_revoked"))
    assert not _score(raw, stop)["functional_pass"]
