import json

import numpy as np
import pytest

from workbench.research.analysis.slam_physics_replay import compare


def _pair(tmp_path, fault=None):
    obs = np.zeros((9, 209), np.float32)
    reference = tmp_path/"observed.npy"
    np.save(reference, obs)
    for name, shift in (("a", 0), ("b", 1)):
        ticks = []
        for i in range(8):
            flag = (shift + i//2) % 2
            ticks.append([i+1, flag, 4+i-.25*flag])
        record = dict(times=ticks, counters=[210, 10, 4])
        if shift and fault:
            fault(obs, record)
        np.save(tmp_path/f"{name}-state.npy", obs)
        (tmp_path/f"{name}-time.json").write_text(json.dumps(record))
    return reference, tmp_path/"a", tmp_path/"b"


def test_pairs_same_step_even_as_cost_changes(tmp_path):
    result = compare(*_pair(tmp_path), block=2, warmup=4)
    assert result["median_saving_ms"] == .25
    assert result["baseline_ms"]["p50"] == 9.5
    assert result["candidate_ms"]["p50"] == 9.25
    assert result["timed_pairs"] == result["faster_steps"] == 4


@pytest.mark.parametrize("column", [0, 6, 27, 58, 208])
def test_rejects_even_one_signed_zero_change_in_warmup(tmp_path, column):
    def change(obs, record):
        obs[2, column] = -0.
    with pytest.raises(ValueError, match="step 2"):
        compare(*_pair(tmp_path, change), block=2, warmup=4)


@pytest.mark.parametrize("field,value", [(0, 2), (1, 0), (2, float("inf")), (2, 0)])
def test_invalid_tick(tmp_path, field, value):
    def change(obs, record):
        record["times"][0][field] = value
    with pytest.raises(ValueError):
        compare(*_pair(tmp_path, change), block=2, warmup=4)


def test_incomplete_coverage(tmp_path):
    def change(obs, record):
        record["counters"][0] -= 1
    with pytest.raises(ValueError, match="56 kernel"):
        compare(*_pair(tmp_path, change), block=2, warmup=4)
    args = _pair(tmp_path)
    with pytest.raises(ValueError, match="opposite"):
        compare(args[0], args[1], args[1], block=2, warmup=4)
