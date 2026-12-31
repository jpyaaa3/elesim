import pytest

from workbench.research.analysis.go2_robust_ramp_pairs import summarize


def records():
    rows, before = [], []
    for i in range(29):
        explore = i < 20
        name = str(i) if explore else f"condition-{i}--" + ("off", "dr", "nominal")[(i-20)%3]
        gate = dict(pair=[0,3], received=True, wait=2)
        before.append(dict(case=name, gate=gate, original="PASS", fault=""))
        item = dict(name=name, exploratory=explore, gate=dict(gate, wait=4))
        for role in ("base", "ramp"):
            item[role] = dict(passed=True, sensors=dict(issues=[]),
                              motion=dict(initial_hash="a", environment_hash="b", command_hash="c",
                                          status="PASS", fault=""))
        rows.append(item)
    return rows, before


def test_keep_exploration_separate_and_detect_new_fault_on_existing_failure():
    rows, before = records()
    before[21]["original"] = "FAIL"
    rows[21]["base"]["passed"] = False
    rows[21]["base"]["motion"]["status"] = "FAIL"
    for i in (0, 21):
        rows[i]["ramp"]["passed"] = False
        rows[i]["ramp"]["motion"].update(status="FAIL", fault="body_envelope")
    result = summarize(rows, before)
    assert result["dr"]["lost"] == []
    assert result["dr"]["new_faults"] == ["condition-21--dr"]
    assert result["exploration"]["lost"] == ["0"]


@pytest.mark.parametrize("damage", ["duplicate", "missing", "hash", "gate", "group", "fault"])
def test_reject_invalid_pairs(damage):
    rows, before = records()
    if damage == "duplicate":
        rows[-1] = rows[0]
    elif damage == "missing":
        rows.pop()
    elif damage == "hash":
        rows[0]["ramp"]["motion"]["initial_hash"] = "x"
    elif damage == "gate":
        rows[0]["gate"] = None
    elif damage == "group":
        rows[20]["exploratory"] = True
    elif damage == "fault":
        rows[0]["ramp"]["motion"]["fault"] = "body_envelope"
    with pytest.raises(ValueError):
        summarize(rows, before)


def test_opportunity_does_not_imply_lift_or_stand():
    from workbench.research.analysis.go2_robust_ramp_pairs import transitions
    rows, _ = records()
    for row in rows:
        for key in ("base","ramp"):
            row[key] = dict(first_front_possible=False,second=None,stand100=False,fault="body_envelope")
    rows[20]["ramp"].update(first_front_possible=True,second={"second":"RR"},fault="")
    rows[21]["ramp"].update(first_front_possible=True,second={"second":"FL"},fault="",stand100=True)
    t = transitions(rows)
    assert t["exploration"]["front_possible"]["after"] == 0
    assert t["inference"]["front_possible"]["after"] == 2
    assert t["inference"]["front_moved"]["after"] == 1
    assert t["inference"]["stand100"]["gained"] == [rows[21]["name"]]
    assert t["inference"]["no_abort"]["after"] == 2
