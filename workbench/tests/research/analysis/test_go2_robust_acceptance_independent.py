"""Independent pose, velocity, stop and second-process evidence checks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_robust_acceptance_independent as audit
from workbench.research.analysis import go2_robust_acceptance_registry as reg
from workbench.tests.research.analysis.test_go2_robust_acceptance_trials import fixture, judge


def test_visible_heading_wrap_and_nonzero_body_attitude(tmp_path):
    stand, condition, raw = fixture()
    result = judge(tmp_path)
    r = raw["rows"]
    r[:, 6] += 360.*(r[:, 6] < 45.)
    audit._motion(raw, condition, result, stand)
    r[:, 4:6] = [.72, -.93]
    stand["feet"][:, :2] = [[.2, .13], [.2, -.13], [-.2, .13], [-.2, -.13]]
    rot = Rotation.from_euler("xyz", r[:, 4:7], degrees=True)
    feet = np.stack([rot.apply(foot) for foot in stand["feet"]], axis=1)
    r[:, 44:56] = (feet+r[:, None, 1:4]).reshape(len(r), 12)
    np.testing.assert_array_equal(audit._stand(r, stand), r[:, 9])
    r[-1, 44] += .015
    assert not audit._stand(r, stand)[-1]


def test_stance_excursion_restarts_only_when_contact_lost():
    r = np.zeros((5, 59))
    r[:, 10] = [20, 10, 5, 30, 30]
    r[:, 44] = [0., .005, .015, .045, .054]
    assert audit._slip(r) == pytest.approx(9.)
    r[2, 10] += .001
    assert audit._slip(r) == pytest.approx(54.)


@pytest.mark.parametrize("field", ["roll", "first_stand", "stable_tick", "final_hold", "brake_peak_mm",
                                  "brake_slip_mm", "brake_net_deg", "turn_deg", "windows", "status_flag"])
def test_disagreement_with_raw_history_is_not_accepted(tmp_path, field):
    stand, condition, raw = fixture()
    result = judge(tmp_path)
    if field == "status_flag":
        raw["rows"][-1, 9] = 0
    elif field == "windows":
        result[field] = []
    else:
        result[field] += 1
    with pytest.raises(ValueError):
        audit._motion(raw, condition, result, stand)


def test_child_comparison_uses_only_source_hashes_and_raw_records(monkeypatch, tmp_path):
    logs = tmp_path/"acceptance"
    logs.mkdir()
    path = logs/"records.json"
    path.write_text("[]")
    records = reg.fingerprint(path)
    ctx = SimpleNamespace(root=tmp_path, plan_hash="a"*64, freeze_hash="b"*64,
                          scores={("slot", "candidate"): dict(status="FAIL", reason="tilt")}, effects={})
    proof = dict(records=records, count=1, motions={"C_old": 1}, digest=audit._digest(ctx))
    def reply(command, **kw):
        assert command[1:4] == ["-B", "-m", audit.MODULE]
        assert command[4:] == [str(tmp_path.resolve()), ctx.plan_hash, ctx.freeze_hash, records]
        assert not kw.get("shell") and "input" not in kw
        return SimpleNamespace(returncode=0, stdout=json.dumps(proof), stderr="")
    monkeypatch.setattr(audit.subprocess, "run", reply)
    assert audit.independent_rescore(ctx).passed
    ctx.scores["slot", "candidate"]["status"] = "PASS"
    with pytest.raises(ValueError, match="mismatch"):
        audit.independent_rescore(ctx)
    ctx.scores["slot", "candidate"]["status"] = "INCOMPLETE"
    with pytest.raises(ValueError, match="unverified"):
        audit.independent_rescore(ctx)
