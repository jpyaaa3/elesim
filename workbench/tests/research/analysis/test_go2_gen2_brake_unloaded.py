from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_brake_unloaded as brake
from workbench.research.analysis.go2_compound_score import commanded


PROFILE = dict(gen2_planted_ticks=0, gen2_bearing_hind=True)


@pytest.fixture
def record():
    c = dict(n=423, key="WQ", tail=300, path="D2", split="A", stratum="load_arm",
             gen2_stage_two=True, gen2_terminal="angular135", boot=True, name="trial",
             gen2_screen="dr226101", robust=dict(mode="gen2"),
             gen2_brake_roles=dict(analysis_only=True, promote=False, batch="dr", index=0))
    n, entry = 550, 450
    rows = np.zeros((n+1, 59))
    rows[:, 0], rows[:, 3], rows[:, 10:14] = np.arange(n+1), .3, 46.
    rows[:, 56:] = commanded(c, n)
    rows[-2, 12] = 5.
    w = np.zeros((n, 19))
    w[:, 0], w[entry:, 1] = 1., 1.
    stages = np.full(n+1, "zero", dtype="U16")
    stages[:423], stages[entry:540], stages[540:n] = "cts", "settle", "hold"
    feedback = np.zeros((n, 52))
    feedback[:, :3], feedback[:, 12:16] = rows[:-1, 56:], rows[:-1, 10:14]
    targets = np.zeros((n, 50))
    targets[:, 0], targets[:, 1] = np.arange(n), w[:, 1]
    terminal = np.zeros((n-entry-1, 39))
    terminal[:, 0], terminal[:, 1] = np.arange(entry, n-1), -1
    return dict(case=json.dumps(c), fault="unloaded_stand", boot=True, rows=rows, write=w,
                attempts=[], boundary=np.zeros(3), prep=np.zeros(5), ms=np.zeros((n, 5)),
                stages=stages, trace=np.zeros((n, 39)), terminal_trace=terminal,
                robust_phase=stages[:-1].copy(), robust_targets=targets, robust_feedback=feedback,
                robust_policy_raw=np.zeros((n, 12)), stand=np.zeros(12),
                source=np.tile([2, 0, -1, -1, -1, 0, 0], (n, 1)))


def evaluate(z, path):
    np.savez(path, **z)
    return brake.audit_file(path, sha256(path.read_bytes()).hexdigest(),
                            dict(kp=np.full(12, 90.)), profile=PROFILE)


def prefix(data, ref, *, bound308):
    assert bound308 and len(data["write"]) == len(data["trace"]) == 549
    assert len(data["rows"]) == len(data["stages"]) == 550
    assert len(data["robust_targets"]) == 549 and data["terminal_trace"][-1, 0] == 548
    assert json.loads(data["case"])["gen2_planted_ticks"] == 0
    return dict(warm_peak=0., hold_peak=0., hold_active=0)


@pytest.mark.parametrize("tag", ["dr226101", "off226101", "prev226102"])
@pytest.mark.parametrize("index,split", [(0, "A"), (1, "open")])
def test_fault_write_is_checked_and_always_fails(record, tmp_path, monkeypatch, tag, index, split):
    monkeypatch.setattr(brake.landing, "check", prefix)
    case = json.loads(record["case"])
    case["gen2_screen"] = tag
    case["split"] = split
    case["gen2_brake_roles"]["index"] = index
    if not tag.startswith("dr"):
        case["gen2_brake_roles"]["batch"] = "off_prev"
    if tag.startswith("off"):
        case["ablate"] = "off"
    record["case"] = json.dumps(case)
    out = evaluate(record, tmp_path/"trial.npz")
    assert not out["complete"] and not out["promote"] and out["status"] == "FAIL"
    assert out["physical_ticks"] == 550 and out["hold_loss"]["trigger_tick"] == 549
    assert out["fault"] == "unloaded_stand" and out["ticks"] == 99
    case["gen2_brake_roles"]["index"] = 1-index
    record["case"] = json.dumps(case)
    with pytest.raises(ValueError, match="unregistered brake protection"):
        evaluate(record, tmp_path/"trial.npz")


@pytest.mark.parametrize("key,index,value", [
    ("rows", (-2, 12), 5.01), ("rows", (-3, 12), 4.), ("robust_feedback", (-1, 14), 9.),
    ("stages", -3, "settle"), ("write", (-1, 1), 0.), ("write", (-1, 8), .01),
    ("source", (-1, 0), 3), ("terminal_trace", (-1, 0), 549),
    ("stand", 1, .02), ("trace", (-1, 0), np.nan),
])
def test_invalid_evidence_is_rejected(record, tmp_path, monkeypatch, key, index, value):
    monkeypatch.setattr(brake.landing, "check", prefix)
    record[key][index] = value
    with pytest.raises((ValueError, AssertionError)):
        evaluate(record, tmp_path/"trial.npz")


def test_no_special_handling_for_other_faults(record, tmp_path, monkeypatch):
    monkeypatch.setattr(brake.landing, "audit_file", lambda *a, **kw: kw["profile"])
    for fault in ("", "lost_support"):
        assert evaluate(dict(record, fault=fault), tmp_path/"trial.npz") == PROFILE
    with pytest.raises(ValueError, match="changed record"):
        brake.audit_file(tmp_path/"trial.npz", "0"*64, {}, profile=PROFILE)
