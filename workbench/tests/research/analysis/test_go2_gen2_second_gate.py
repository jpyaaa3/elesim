import pytest
from workbench.research.analysis.go2_gen2_second_gate import inspect,COMMANDS,ROLES


def screen():
    labels=ROLES|{"prev226101","prev226102"}
    return {k+str(i):(k,{role:dict(violations=[],profile="random",criteria_version=2,
             independent=True,solver_free=True,final_hold=100,execution="finished",fault="",
             passed=True,reached=True,initial_hash="a",environment_hash="b",command_hash="c")
             for role in labels}) for i in range(2) for k in COMMANDS}


def test_stop_on_one_lost_success_and_report_unexecuted():
    data=screen()
    assert inspect(data)["eligible_for_A"]
    data.pop("WQ0")
    assert not inspect(data)["eligible_for_A"]
    data["WE1"][1]["dr226102"].update(violations=[[586,"home100"]],passed=False,final_hold=99)
    report=inspect(data)
    assert report["stop"] and report["missing"]==1
    assert report["seeds"]["226102"]["lost"]==["WE1"]


def test_one_shared_tracking_miss_only():
    data=screen()
    for i in range(2):
        for row in data["WE"+str(i)][1].values():
            row.update(passed=False,violations=[[350,"tracking"]])
        assert inspect(data)["stop"]==bool(i)
    data["WE1"][1]["base"]["initial_hash"]="wrong"
    with pytest.raises(ValueError):
        inspect(data)
