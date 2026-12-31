import pytest
from workbench.research.analysis.go2_gen2_loaded_retest import COMMANDS, original
from workbench.research.analysis.go2_gen2_second_gate import ROLES


def groups():
    out = {}
    for family in ("tip", "matched", "rail65"):
        dynamic=family=="rail65"
        for k in COMMANDS:
            name="rail65-cylinder-"+k if dynamic else family+"-d2-"+k+"-385"
            out[name]=(k,{r:dict(violations=[],profile="random",criteria_version=2,
                independent=True,solver_free=True,final_hold=100,execution="finished",fault="",
                passed=True,reached=True,initial_hash="a",environment_hash="b",command_hash="c",
                release=420 if dynamic else 385,transport=dict(mode="G" if family=="tip" else "H",
                  bounded=True,load_kg=.5 if dynamic else .25,span_mm=65,rail_error_mm=.3,
                  arm=dict(readback_confirmed=True),rates=dict(complete=True)))
                for r in ROLES|{"prev226101","prev226102"}})
    return out


def test_regression_cannot_replace_fresh_screen():
    data=groups()
    r=original(data)
    assert r["ready_for_screen"] and not r["eligible_for_A"] and not r["promote"]
    x=data["rail65-cylinder-WE"][1]["dr226102"]
    x.update(violations=[[620,"home100"]],final_hold=99,passed=False)
    r=original(data)
    assert r["stop"] and r["original_rail"]["226102"]["lost"]==["rail65-cylinder-WE"]


@pytest.mark.parametrize("field,value",[("span_mm",18),("load_kg",.25),("rail_error_mm",1.01)])
def test_reject_lighter_or_unmeasured_retest(field,value):
    data=groups()
    data["rail65-cylinder-WQ"][1]["prev226101"]["transport"][field]=value
    with pytest.raises(ValueError):
        original(data)
