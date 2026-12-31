"""Use a synthetic public roster and motor records to exercise XC phase audits."""
import json
from itertools import product

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_phase_intervention as phase


@pytest.fixture
def roster(tmp_path, monkeypatch):
    plans = tmp_path/"xe01/plans"
    plans.mkdir(parents=True)
    rows = []
    for actor in ("xc01", "xc02"):
        path = plans/(actor+".npz")
        path.write_bytes(actor.encode())
        for i in (0, 3):
            rows.append(dict(name=f"xe01-{i}-{actor}", split="development", n=365+i,
                             robust=dict(mode="context", path="/trial/plans/"+path.name,
                                         sha256=phase.fingerprint(path))))
    source = plans/"xe01.json"
    source.write_text(json.dumps(rows))
    monkeypatch.setattr(phase, "XC_PLAN", phase.fingerprint(source))
    return tmp_path, {row["name"]: row for row in rows}


def test_each_phase_changes_only_the_external_switch_and_trial_name(roster):
    root, parents = roster
    rows = phase.xc_plan(root)
    assert len(rows) == 16
    assert {r["name"] for r in rows} == {
        f"{n}-{p}" for n, p in product(parents, ("off_walk", "off_prebrake", "off_decel", "off_land"))
    }
    for row in rows:
        parent, switch = row["name"].rsplit("-", 1)
        assert row == dict(parents[parent], name=row["name"], ablate=switch)


@pytest.mark.parametrize("file", ["xe01.json", "xc01.npz", "xc02.npz"])
def test_changed_registration_or_checkpoint_rejected(roster, file):
    root, _ = roster
    (root/"xe01/plans"/file).write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed xe01|unexpected xe01"):
        phase.xc_plan(root)


def test_duplicate_variant_rejected_before_replay(roster):
    root, _ = roster
    rows = phase.xc_plan(root)
    rows[-1] = rows[0]
    folder = root/"xp01"
    (folder/"plans").mkdir(parents=True)
    (folder/"plans/xp01.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="roster"):
        phase.audit(folder, xc=True)


def trace():
    return dict(stand=0, arm0=0, history0=0, mu=0, servo_gain=0, fault="", stages=["walk"]*61,
                rows=np.zeros((61, 59)), write=np.zeros((60, 19)),
                robust_policy_raw=np.zeros((60, 12)), robust_targets=np.zeros((60, 50)))


@pytest.mark.parametrize(("tick", "position", "role"), [
    (2, 0, "off_walk"), (4, 0, "off_prebrake"), (50, 0, "off_prebrake"),
    (52, 0, "off_decel"), (52, 1, "off_land"),
])
def test_request_write_and_response_in_registered_window(tick, position, role):
    old, raw = trace(), trace()
    old["write"][tick, 1] = raw["write"][tick, 1] = position
    old["write"][tick, 7] = .01
    old["robust_targets"][tick, [2, 14, 38]] = .01
    old["rows"][tick+1, 10] = .1
    effect = phase.verify_effect(old, raw, role, 52)
    assert effect["first_write"] == tick
    assert effect["next_tick"] and effect["load_changed"]
    for other in set(phase.PHASES)-{role}:
        with pytest.raises(ValueError, match="outside registered phase"):
            phase.verify_effect(old, raw, other, 52)


def test_inactive_switch_is_not_evidence_of_effect():
    old, raw = trace(), trace()
    assert not phase.verify_effect(old, raw, "off_land", 52)["applied"]
    raw["fault"] = "unexpected"
    with pytest.raises(AssertionError):
        phase.verify_effect(old, raw, "off_land", 52)
