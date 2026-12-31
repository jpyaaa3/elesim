"""Only fully matched public training references may feed xp06."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_pitch_training as probe
from workbench.research.experiments.go2_robust_reserve_cases import _hashes


def source():
    row = dict(split="train", train_block=0, train_budget=76064, train_slot=4,
               train_reserve=False, family=7, key="WE", cmd=[.8, 0., -.8], switch=[],
               impact_decay=True, n=364, tail=220, physical={"leg_gain":[1.,.91,1.,.91]},
               branch="dr-1216201", noise_seed=42, robust=dict(mode="context", path="initial",
               sha256=probe.INITIAL, sign=-1, explore=6, noise=71, occurrence=0))
    row.update(_hashes(row))
    return row


def test_registered_triplets(monkeypatch):
    def stub(root):
        for slot in probe.SOURCES:
            yield slot, dict(source(),train_slot=slot), None
    monkeypatch.setattr(probe, "sources", stub)
    cases = probe.plan(None)
    assert len({c["name"] for c in cases}) == 9
    for i in (0, 3, 6):
        trio = cases[i:i+3]
        assert {c["pitch_relief"] for c in trio} == {0, 1, -1}
        for c in trio:
            assert c["split"] == "development" and not any(k.startswith("train") for k in c)
            assert set(c["robust"]) == {"mode","path","sha256"}
            assert c["physical"] == source()["physical"] and c["noise_seed"] == 42


@pytest.mark.parametrize("patch", [dict(family=3), dict(train_block=1), dict(train_reserve=True),
                                   dict(split="validation"), dict(n=365), dict(physical={})])
def test_refuse_unmatched_parent(patch):
    with pytest.raises(ValueError):
        probe.deterministic(dict(source(), **patch), 0)


def reference():
    return dict(rows=np.ones((5,59)), write=np.ones((4,19)), robust_targets=np.ones((4,50)),
                landing_log=np.empty((0,11)), rl_options=np.array([[0.,6.,0.,0.,.5,np.log(.5)]]),
                sensor_timestamp=np.zeros((4,4)), elapsed_ms=np.ones(4))


def test_probability_only():
    before = reference()
    new = deepcopy(before)
    new["rl_options"][:,4:6] = (1.,0.)
    new["elapsed_ms"] *= 2
    assert probe.compare_arrays(before,new) == 6
    new["rl_options"][0,2] = 1.
    with pytest.raises(AssertionError):
        probe.compare_arrays(before,new)


@pytest.mark.parametrize("field",["rows","write","robust_targets","sensor_timestamp"])
def test_complete_replay_required(field):
    old = reference()
    new = deepcopy(old)
    new["rl_options"][:,4:6] = (1.,0.)
    new[field][-1,-1] += 1.e-10
    with pytest.raises(AssertionError,match=field):
        probe.compare_arrays(old,new)
    del new[field]
    with pytest.raises(ValueError,match="incomplete"):
        probe.compare_arrays(old,new)
