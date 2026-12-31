"""Invariants of the release-bound paired screen and the signed retry."""
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_deadline_child as child
from workbench.research.support import go2_gen2_deadline_bundle as bundle
from workbench.research.support import go2_gen2_deadline_edges as edges
from workbench.research.experiments import go2_gen2_deadline_contract as contract


def test_worker_uses_its_committed_criteria_for_both_entry_points():
    src = bundle.worker_contract(Path(contract.__file__).read_bytes())
    assert b"..support.go2_gen2_criteria" not in src
    assert b"from .go2_gen2_criteria import criteria" in src
    assert b"from go2_gen2_criteria import criteria" in src
    with pytest.raises(ValueError):
        bundle.worker_contract(src)


@pytest.mark.parametrize("phase,n,want", [("pulse",8,"continue"),("restart",16,"further_checks")])
def test_incomplete_or_failed_screen_never_promotes(phase, n, want):
    row = dict(measured=n, observed=n)
    record = dict(parity=list(range(16)), summary=dict(dr=row), impossible=False,
                  screen_pass=phase=="restart", training_budget_verified=True)
    assert child.decision(record, phase) == want
    assert child.decision(dict(record,impossible=True), phase) == "stop"
    if phase == "restart":
        assert child.decision(dict(record,training_budget_verified=False), phase) == "stop"
    row["observed"] = n-1
    assert child.decision(record, phase) == "stop"
    with pytest.raises(ValueError):
        child.decision(dict(record,parity=[]), phase)


def test_neighbourhood_cannot_smuggle_a_different_payload():
    row = dict(key="WQ", n=474, gen2_edge=contract.EDGE, switch=[[121,[.8,0.,-.8]]],
               gen2_carry={"mass":3.0})
    with pytest.raises(ValueError, match="changed public gripper"):
        contract.gripper_donor(row)


def test_exposure_transfer_cannot_touch_selection(monkeypatch):
    inventory = dict(public=dict(scene=["1"*64,"2"*64],family=["3"*64,"4"*64]),
                     training=dict(scene=["5"*64],family=["6"*64]),
                     selection=dict(scene=["7"*64],family=["8"*64]))
    new = dict(scene=["1"*64], family=["3"*64])
    monkeypatch.setattr(edges.train,"inventory",lambda *args,**kwargs:new)
    monkeypatch.setattr(edges.train,"family",lambda c:"3"*64)
    monkeypatch.setattr(edges.train,"physical_id",lambda c:"1"*64)
    result, moved = edges.split(inventory,None,None)
    assert moved == new
    assert result["selection"] == inventory["selection"]
    assert result["training"]["family"] == ["3"*64, "6"*64]
    assert result["public"]["family"] == ["4"*64]
    new["family"].append("8"*64)
    with pytest.raises(ValueError,match="exposed"):
        edges.split(inventory,None,None)
