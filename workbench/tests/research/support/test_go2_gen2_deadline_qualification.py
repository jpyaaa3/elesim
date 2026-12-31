"""Public qualification gates on synthetic records only."""
from copy import deepcopy
from random import Random

import pytest

from workbench.research.support import go2_gen2_deadline_qualification as q


def _records(stage):
    proof = []
    rows = {}
    for side,mode,kg in (("weak","H",1.),("new","G",.5)):
        for key in q.KEYS:
            scene = key+side
            proof.append(dict(group=stage,key=key,side=side,scene=scene,mode=mode,kg=kg,
                              kind="climb",axis="W",start=100,recovery_end=170))
            rows[scene] = dict(scene=scene,key=key,balance=True,observed=True,passed=True,
                               stand=True,precise_stand=False,command=True,
                               arm=dict(mode=mode,payload_kg=kg,simultaneous_ticks=100,
                                        braking_four_axes_ticks=11),
                               terrain=dict(exposed=True,complete=True,kind="climb",axis="W",
                                            flat_after_release=True),
                               impact=[dict(passed=True,complete_impulse=True,observed_recovery=True,
                                            start=100,recovery_end=170)])
    return proof,{k:deepcopy(rows) for k in ("candidate","off","previous")}


def test_partial_denominator_and_physical_losses():
    proof,scores = _records("m2")
    valid = q.verdict("m2",226101,proof,scores)
    assert valid["decision"]=="preliminary_only" and not valid["promote"] and not valid["freeze"]
    assert valid["roles"]["candidate"]["precise_stand"]==0
    del scores["candidate"]["WQnew"]
    result = q.verdict("m2",226101,proof,scores)
    assert result["denominator"]==16 and result["decision"]=="hold"
    assert result["roles"]["candidate"]["unrun"]==["WQnew"]
    scores["candidate"]["WEweak"].update(balance=False,observed=False,passed=False)
    assert q.verdict("m2",226101,proof,scores)["decision"]=="reject"


def test_pressure_and_unseen_rows_are_distinct():
    proof,scores = _records("m2")
    target = scores["candidate"]["SQnew"]
    target.update(command=False,passed=False)
    result = q.verdict("m2",226101,proof,scores)
    assert result["decision"]=="reject" and result["lost"]["off"]==["SQnew"]
    for role in ("off","previous"):
        scores[role]["SQnew"].update(command=False,passed=False)
    assert q.verdict("m2",226101,proof,scores)["decision"]=="preliminary_only"
    scores["candidate"]["SEweak"].update(command=False,passed=False)
    assert q.verdict("m2",226101,proof,scores)["decision"]=="reject"
    with pytest.raises(ValueError,match="unregistered"):
        q.verdict("m2",226101,proof[:-1]+[proof[0]],scores)
    with pytest.raises(ValueError,match="unregistered"):
        q.verdict("terrain",226101,proof,scores)


@pytest.mark.parametrize("stage,field", [
    ("m2","braking_four_axes_ticks"),("terrain","flat_after_release"),("impact","observed_recovery"),
])
def test_missing_exposure_cannot_advance_or_count_as_policy_gain(stage,field):
    proof,scores = _records(stage)
    record = scores["candidate"]["DQnew"]
    data = {"m2":record["arm"],"terrain":record["terrain"],"impact":record["impact"][0]}[stage]
    data[field] = False
    result = q.verdict(stage,226102,proof,scores)
    assert result["decision"]=="hold" and not result["lost"]["off"]
    assert result["roles"]["candidate"]["unverified"]==["DQnew"]


def test_heightfield_commands_reach_flat_exit_in_nominal_kinematics():
    for key in q.KEYS:
        for weak in (True,False):
            course = q._terrain(key,weak,Random(37))
            row = dict(key=key,path="D2",arm_diagnostics=True,n=479,tail=300,
                       gen2_ideal=True,gen2_surface=q._floor(key,course["switch"][0][0],1,Random(3)),
                       **course)
            margin = q._course_check(row)
            assert margin["planned_exit_margin_m"]>=.60
            assert margin["planned_lateral_m"]<1.55


def test_single_screen_stays_at_eight_plants_and_48_physical_trials():
    panels = {str(k):[dict(n=500)]*(8 if k<4 else 4) for k in range(8)}
    summary = q._budget(panels)
    assert summary["boots"]==8 and summary["runs"]==48 and summary["ticks"]==38400
