"""Regression checks for counting actual changes in repeated public stops."""
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def ledger(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_brake_coverage
    return go2_gen2_deadline_brake_coverage


def test_distinct_scene_and_first_failure(ledger):
    parent = {"a":dict(passed=True), "b":dict(passed=False,first_violation=dict(tick=31)),
              "c":dict(passed=False,first_violation=dict(tick=20))}
    probes = [dict(a=(1,True),b=(30,False)), dict(a=(4,False),b=(15,True),c=(20,False))]
    seen, gains, losses = ledger.merge(parent,probes)
    assert seen == {"a":2,"b":2}
    assert gains == {"b":1} and losses == {"a":1}


@pytest.mark.parametrize("field", ["ramp","pulse"])
def test_no_output_change_requires_exact_match(ledger,field):
    flags = {k:True for k in ledger.FIELDS}
    flags.update(ticks=19, first_violation=None, fault="")
    a = dict(**flags, evidence=dict(hash="a",engine="x"), arm=dict(mode="G"),
             checkpoint="v10",scene="s",key="AQ")
    b = deepcopy(a)
    b["evidence"]["hash"] = "b"
    r = dict(arm="G", key="AQ",scene="s",writer=dict(first=None),hashes=["a","b"],original=flags)
    r[field] = flags.copy()
    assert ledger.compare(a,b,r,field) is None
    b["passed"] = r[field]["passed"] = False
    with pytest.raises(ValueError,match="without changed"):
        ledger.compare(a,b,r,field)
    r["writer"]["first"] = 18
    assert ledger.compare(a,b,r,field)==18
    r["writer"]["first"] = 19
    with pytest.raises(ValueError,match="late"):
        ledger.compare(a,b,r,field)
    r["hashes"].reverse()
    with pytest.raises(ValueError,match="receipt"):
        ledger.compare(a,b,r,field)
