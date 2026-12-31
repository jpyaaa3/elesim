"""Exercise the two ordered decisions using synthetic profiles only."""
from copy import deepcopy
import json

import pytest

from workbench.research.analysis import go2_gen2_surface_field_admission as admission
from workbench.tests.research.analysis.test_go2_gen2_surface_field_gate import _fail, _sample


def _device():
    return dict(controller="toe259f", gpu_uuid=sorted(admission.GPU_IDS)[0],
                registration_sha256="0"*64, receipt_sha256="1"*64,
                screen_bundle="2"*64, weights={r: admission.digest(r) for r in admission.ACTORS})


def _identity():
    return admission._identity(_device(), "3"*64)


def _completed(n):
    return [(b.name, admission.digest(b.name), [_sample(i%12*8+k, b.split) for k in range(8)])
            for i, b in enumerate(list(admission.batches())[:n])]


def test_two_complete_splits_never_promote_alone():
    prior = _completed(24)
    for length in (0, 12, 24):
        result = admission.decision(_identity(), prior[:length])
        assert result["executed"] == length*8 and result["physical_runs"] == length*72
        assert result["paired_motion"] == (length == 24)
        assert result["eligible_for_B"] == (length >= 12)
        assert result["retention_required"] and not result["promote"] and not result["final_accepted"]
        assert result["next_trial"] == (prior[length][0] if length < 24 else None)
        json.dumps(result, allow_nan=False)


def test_cannot_advance_after_lost_success():
    prefix = _completed(2)
    _fail(prefix[0][2][0], prior=True)
    blocked = admission.decision(_identity(), prefix[:1])
    assert blocked["stop"] and not blocked["eligible_for_B"] and blocked["next_trial"] is None
    with pytest.raises(ValueError, match="continued"):
        admission.decision(_identity(), prefix)


def test_wrong_trial_and_repeated_records_and_checkpoints():
    prefix = _completed(2)
    with pytest.raises(ValueError, match="order"):
        admission.decision(_identity(), prefix[1:])
    same = deepcopy(prefix)
    same[1][2][1].scores["base"]["sha256"] = same[0][2][0].scores["prev226102"]["sha256"]
    with pytest.raises(ValueError, match="reused"):
        admission.decision(_identity(), same)
    same = deepcopy(prefix)
    same[1][2][0].case["scene"] = same[0][2][1].case["scene"]
    with pytest.raises(ValueError, match="repeated"):
        admission.decision(_identity(), same)
    device = _device()
    device["weights"]["dr226101"] = device["weights"]["nom226101"]
    with pytest.raises(ValueError, match="distinct"):
        admission._identity(device, "a"*64)


def test_early_b_flag_cannot_replace_verified_inputs(tmp_path):
    previous = admission.decision(_identity(), [])
    previous["eligible_for_B"] = True
    previous["next_trial"] = "dev3Bfriction0"
    with pytest.raises(ValueError, match="prefix"):
        admission._prefix(tmp_path, _identity(), {}, previous)
    previous["inputs"] = {"dev3Bfriction0": "a"*64}
    with pytest.raises(ValueError, match="noncontiguous"):
        admission._prefix(tmp_path, _identity(), {}, previous)
