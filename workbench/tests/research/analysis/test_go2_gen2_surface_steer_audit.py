"""Compare synthetic GPU1 reports against the actual paired NPZ reader."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_steer_audit as audit
from workbench.tests.research.analysis.test_go2_gen2_surface_steer_trace import _pair


def _reports(root, index=1, *, saturation=0, response=11, steer=.1):
    key, labels = audit.TARGETS[index]
    traces = _pair(root, saturation=saturation, response=response, steer=steer)
    reports = []
    for limited, trace in zip((False, True), traces, strict=True):
        trial = ("limited" if limited else "control") + str(index)
        folder = root/("jobs-"+trial)/"optimized/work/trials/results"
        folder.mkdir(parents=True)
        measured = {}
        for i, label in enumerate(labels):
            name = f"{label}-surface3-carry-{index}-{key}"
            case = dict(json.loads(trace["case"]), name=name, gen2_screen=label, key=key, boot=True)
            raw = folder/(name+".npz")
            np.savez(raw, **dict(trace, case=json.dumps(case), plan_hash="a"*64))
            score = dict(passed=limited, command_hash="b"*64, initial_hash="c"*64, environment_hash="d"*64)
            measured[label] = dict(name=raw.name, sha256=audit.fingerprint(raw), score=score,
                                   prior=str(i+1)*64)
        device = dict(gpu_uuid=audit.GPU, screen_bundle=("e" if limited else "f")*64)
        reports.append(dict(index=index, trial=trial, plan="a"*64, device=device, limited=limited,
                            parent_review=audit.REVIEW, measured=measured, public_only=True,
                            analysis_only=True, training=False, promote=False))
    return reports


@pytest.mark.parametrize("index", [1, 2, 3])
def test_compare_requires_a_measured_write_and_preserves_both_seeds(tmp_path, index):
    control, limited = _reports(tmp_path, index, saturation=2, response=13)
    result = audit.compare(tmp_path, index, control, limited)
    assert result["index"] == index and result["public_only"]
    assert result["training"] is result["promote"] is False
    assert tuple(result["paired"]) == audit.TARGETS[index][1]
    for row in result["paired"].values():
        assert row["recovered"] and not row["lost"]
        proof = row["comparison"]
        assert proof["matched_prefix"] and not proof["noop"]
        assert (proof["first_mask"], proof["first_write"], proof["first_response"]) == (10, 12, 13)


def test_gpu1_control_success_does_not_inherit_the_old_gpu2_loss(tmp_path):
    control, limited = _reports(tmp_path, 3)
    for row in control["measured"].values():
        row["score"]["passed"] = True
    limited["measured"]["dr226102"]["score"]["passed"] = False
    rows = audit.compare(tmp_path, 3, control, limited)["paired"]
    assert not any(row["recovered"] for row in rows.values())
    assert not rows["dr226101"]["lost"] and rows["dr226102"]["lost"]
    assert rows["dr226101"]["control"] and rows["dr226101"]["limited"]


@pytest.mark.parametrize("key,value", [
    ("trial", "control1"), ("plan", "0"*64), ("device.screen_bundle", "f"*64),
    ("index", 2), ("limited", 1), ("parent_review", "0"*64), ("device.gpu_uuid", "other"),
    ("training", True), ("promote", True), ("analysis_only", False), ("public_only", False),
    ("measured.dr226102.name", "another.npz"), ("measured.dr226102.prior", "0"*64),
    ("measured.dr226102.score.initial_hash", "0"*64),
    ("measured.dr226102.score.command_hash", "0"*64),
    ("measured.dr226102.score.environment_hash", "0"*64),
])
def test_compare_rejects_mismatched_reports(tmp_path, key, value):
    control, limited = _reports(tmp_path)
    *path, field = key.split(".")
    target = limited
    for part in path:
        target = target[part]
    target[field] = value
    with pytest.raises(ValueError, match="different plans|unpaired steering|different steering inputs"):
        audit.compare(tmp_path, 1, control, limited)


def test_missing_second_seed_is_not_a_smaller_paired_panel(tmp_path):
    control, limited = _reports(tmp_path, 3)
    del control["measured"]["dr226102"]
    with pytest.raises(ValueError, match="unpaired steering"):
        audit.compare(tmp_path, 3, control, limited)


@pytest.mark.parametrize("arm", [0, 1])
def test_compare_rechecks_both_record_hashes(tmp_path, arm):
    reports = _reports(tmp_path)
    row = reports[arm]["measured"]["dr226102"]
    raw = tmp_path/("jobs-"+reports[arm]["trial"])/"optimized/work/trials/results"/row["name"]
    raw.write_bytes(b"changed after independent audit")
    with pytest.raises(ValueError, match="fingerprint"):
        audit.compare(tmp_path, 1, *reports)


def test_success_flags_cannot_substitute_for_steering_evidence(tmp_path):
    reports = _reports(tmp_path, steer=-.1, response=None)
    with pytest.raises(ValueError, match="required steering intervention"):
        audit.compare(tmp_path, 1, *reports)
