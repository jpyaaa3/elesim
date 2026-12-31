import pytest

from workbench.research.analysis.go2_gen2_shortlist import COMMANDS,ROLES,compare


def sample():
    return {axis+"-"+d:{tag:dict(status="PASS",violations=[],initial_hash="a",environment_hash="b",
        command_hash="c",fault="",roll=0.,pitch=0.,execution="finished",solver_free=True,independent=True,
        final_hold=120,effect=dict(applied=True),arm_delivery=dict(reached=True)) for tag in ROLES}
        for d in COMMANDS for axis in ("axis","turn")}


def test_shortlist():
    rows=sample()
    tag="dr226101"
    assert compare(rows)[tag]["screen_only"]
    rows["axis-DE"][tag]["arm_delivery"]["reached"]=False
    assert compare(rows)[tag]["arm_missed"]==["axis-DE"]
    assert not compare(rows)[tag]["screen_only"]
    rows["axis-DE"][tag]["arm_delivery"]["reached"]=True
    rows["turn-AQ"][tag].update(status="FAIL",violations=[[504,"stand_revoked"]])
    result=compare(rows)[tag]
    assert not result["screen_only"] and result["unsafe"]==["turn-AQ"]
    rows["turn-AQ"][tag].update(violations=[[300,"tracking"]])
    assert not compare(rows)[tag]["screen_only"]
    rows["axis-DE"]["base"]["initial_hash"]="bad"
    with pytest.raises(ValueError):
        compare(rows)
    del rows["axis-DE"]
    with pytest.raises(ValueError):
        compare(rows)
