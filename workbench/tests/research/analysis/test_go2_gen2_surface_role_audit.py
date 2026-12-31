"""Role replay must retain plant, payload and material evidence separately."""
from hashlib import sha256
import json

import pytest

from workbench.research.analysis import go2_gen2_surface_role_audit as panel


@pytest.mark.parametrize("held", (True, False))
@pytest.mark.parametrize("reached", (True, False))
@pytest.mark.parametrize("complete", (True, False))
def test_requires_all_three_checks(held, reached, complete):
    mechanical = {"bounded": held, "mode": "H"}
    ground = {"reached": reached, "complete": complete}
    result = panel._delivery(mechanical, ground)
    assert result["held_bounded"] is mechanical["bounded"] is held
    assert result["bounded"] is (held and reached and complete)
    assert result["ground"] == ground


def test_does_not_coerce_missing_proof():
    with pytest.raises(ValueError):
        panel._delivery({"bounded": True}, {"reached": 1, "complete": True})


@pytest.mark.parametrize("problem", ("missing", "mutated", "duplicate", "manifest", "unaccepted"))
def test_incomplete_or_changed_rollout_rejected(tmp_path, problem):
    folder = tmp_path/"work/trials"
    (folder/"results").mkdir(parents=True)
    payload = b"trajectory"
    pin = sha256(payload).hexdigest()
    filename = "dr226101-surface3-carry-0-WQ.npz"
    manifest = {"artifacts": {"work/trials/results/"+filename: {"sha256": pin}}}
    source = folder/"results"/filename
    source.write_bytes(payload)
    receipt = folder/"receipt.json"
    index = {"accepted": True, "files": {filename: pin}}
    receipt.write_text(json.dumps(index))
    plan = [{"name": filename[:-4]}]
    panel._receipt(tmp_path, plan, manifest)
    if problem == "duplicate":
        plan *= 2
    elif problem == "missing":
        index["files"].clear()
    elif problem == "manifest":
        manifest["artifacts"]["work/trials/results/"+filename]["sha256"] = "0"*64
    elif problem == "mutated":
        source.write_bytes(payload+b"-changed")
    else:
        index["accepted"] = False
    receipt.write_text(json.dumps(index))
    with pytest.raises(ValueError):
        panel._receipt(tmp_path, plan, manifest)
