"""Small physical clocks and synthetic public panel inventories."""
import json
import sys

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_all_stops_pairs as pairs


CASE = dict(n=6, gen2_impacts={"events": [{"start": 1}]})


def sample(*active):
    n = 10
    rows, targets, write = np.zeros((n+1, 59)), np.zeros((n, 50)), np.zeros((n, 19))
    rows[:, 0], targets[:, 0] = np.arange(n+1), np.arange(n)
    write[:, :2] = 1
    targets[:, 1] = 1
    guard = np.zeros((n, 12))
    for k in active:
        guard[k, 1] = targets[k, 29] = targets[k, 41] = write[k, 10] = .001
    return dict(rows=rows, robust_targets=targets, write=write, trace=np.zeros((n, 39)),
                robust_feedback=np.zeros((n, 52)), robust_policy_raw=np.zeros((n, 12)),
                robust_phase=np.array(["walk"]*2 + ["transfer"]*2 + ["walk"]*2 + ["transfer"]*4),
                rl_sensors=np.zeros((n, 26)), cts_transfer_guard=guard, cts_transfer_base=np.zeros((n, 12)),
                arm_measured=np.zeros((n, 12)), arm_target=np.zeros((n, 4)), e2_ground=np.zeros((n, 4, 3)),
                domain_contacts=np.array([[1, 4, 30]]), domain_force=np.zeros((0, 4)),
                pos=np.zeros((3, 3)), quat=np.zeros((3, 4)), g2_wrench=json.dumps([{"tick": 1}]),
                g2_impact_pose=np.zeros((1, 7)), g2_onset_poses=np.zeros((1, 3, 7)),
                g2_applied=np.zeros((1, 5, 6)), g2_origin=np.zeros((1, 3)), g2_cleared=np.zeros((1, 6)))


def test_intermediate_stop_and_post_write_divergence():
    new = sample(2, 8)
    new["domain_contacts"] = np.array([[1, 4, 30], [2, 8, 30]])
    new["rows"][3, 5] = 1
    new["e2_ground"][2] = 1
    detail, mid, writer = pairs.traces(sample(), sample(8), new, CASE, "off")
    assert mid == 1 and detail["trace"] == 2 and writer["first"] == 2
    assert detail["writer"]["joint"] == 3


@pytest.mark.parametrize("key", ["domain_contacts", "e2_ground", "g2_applied", "g2_impact_pose",
                                  "g2_onset_poses", "rows", "arm_target", "robust_feedback", "write"])
def test_reject_pre_trigger_drift(key):
    new = sample(2)
    new[key][0, -1] += 1
    with pytest.raises(ValueError):
        pairs.traces(sample(), sample(8), new, CASE, "parent")


def test_no_middle_stop_requires_full_final_replay():
    detail, mid, writer = pairs.traces(sample(), sample(6), sample(6), CASE, "parent")
    assert detail["writer"]["first"] == 6 and not mid and writer["first"] is None
    for key in ("domain_contacts", "robust_feedback", "arm_measured", "rows"):
        new = sample(6)
        new[key][-1, -1] += 1
        with pytest.raises(ValueError):
            pairs.traces(sample(), sample(6), new, CASE, "parent")
    with pytest.raises(ValueError):
        pairs.traces(sample(), sample(6), sample(8), CASE, "parent")


def test_walk_and_nonzero_command_rejected():
    with pytest.raises(ValueError, match="during motion"):
        pairs.traces(sample(), sample(), sample(4), CASE, "parent")
    new = sample(2)
    new["robust_feedback"][2, 0] = 1.
    with pytest.raises(ValueError, match="during motion"):
        pairs.traces(sample(), sample(), new, CASE, "parent")


@pytest.mark.parametrize("job,seed", pairs.JOBS.items())
def test_both_panels_and_distinct_references(job, seed, monkeypatch, tmp_path):
    def verified(base, name, plant, study, *, count=16):
        assert plant == seed
        if name == job:
            assert study == "transfer-m2impact" and count == 32
            scenes = range(32)
        else:
            assert count == 16
            scenes = range(16, 32) if study.endswith("impact") else range(16)
        return name, {r: dict.fromkeys(scenes, study) for r in pairs.transfer.ROLES}

    def compare(field, role, old, prior, new):
        assert prior == "transfer-" + old and new == pairs.STUDY
        def pair(value):
            return dict(trace=0, writer={"first": None}, fault=["", ""],
                        **{k: [value, role == "parent"] for k in pairs.transfer.FLAGS})
        return dict(**pair(False), vs_1175=pair(True))

    monkeypatch.setattr(pairs.transfer, "verified", verified)
    monkeypatch.setattr(pairs, "compare", compare)
    result = pairs.review(tmp_path, job)
    assert len(result["reference_reviews"]) == 4 and result["promote"] is False
    assert result["summary"]["total"]["pairs"] == 64
    assert result["summary"]["total"]["recovered"]["passed"] == 32
    assert result["summary_1175"]["off"]["lost"]["balance"] == 32


def test_pending(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["audit", "v2-control118110", "--base", str(tmp_path), "--wait-seconds", "0"])
    assert pairs.main() == 2
    assert json.loads(capsys.readouterr().out)["state"] == "pending"


def test_scores_bound_to_replayed_output(monkeypatch, tmp_path):
    from contextlib import nullcontext

    case = dict(CASE, split="screen", scene="test", name="actor-test", robust={"sha256": "ckpt"})
    data = {}
    def score(label, passed, *active):
        data[label] = dict(sample(*active), case=json.dumps(case), plan_hash=label, fault="",
                           rl_checkpoint="ckpt", rl_updates=10)
        return dict(evidence=dict(name=case["name"], engine="sim", hash=label, plan=label),
                    scene="test", key="x", role="v10", checkpoint="ckpt", ticks=10, fault="",
                    first_violation=None, **{k: passed for k in pairs.transfer.FLAGS})

    monkeypatch.setattr(pairs.transfer, "source", lambda field, row: nullcontext(data[row["evidence"]["hash"]]))
    old, prior, new = score("old", False), score("prior", True, 6), score("new", True, 6)
    result = pairs.compare(tmp_path, "parent", old, prior, new)
    assert result["reproduced_1175"] and result["passed"] == [False, True]
    assert result["vs_1175"]["passed"] == [True, True]
    new["balance"] = False
    with pytest.raises(ValueError, match="without output"):
        pairs.compare(tmp_path, "parent", old, prior, new)
    new["evidence"]["plan"] = "other"
    with pytest.raises(ValueError, match="unmatched evidence"):
        pairs.compare(tmp_path, "parent", old, prior, new)
