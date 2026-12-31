"""D2 control repeats are evidence for the material response, not new scenes."""
from collections import Counter
from copy import deepcopy

import pytest

from workbench.research.analysis.go2_gen2_surface_probe import group, paired_cases, report
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.research.support.go2_gen2_surface_unloaded import STRATA, materialize


@pytest.mark.parametrize("stratum", STRATA)
def test_uniform_repeats_follow_only_boundary_scenes(stratum):
    primary = materialize(stratum)
    cases = paired_cases(stratum)
    assert [c for case in primary for c in group(case)] == cases
    assert len({c["name"] for c in cases}) == 64
    assert Counter(Counter(c["scene"] for c in cases).values()) == {1: 32, 2: 16}
    for case in primary:
        batch = group(case)
        spec = case["gen2_surface"]
        if spec["before"] == spec["after"]:
            assert batch == [case]
            continue
        _, control, repeat = batch
        assert control["scene"] == repeat["scene"] != case["scene"]
        for c in (control, repeat):
            assert c["scene"] == scene_id(c)
            assert c == dict(case, name=c["name"], scene=c["scene"],
                             gen2_surface=dict(spec, after=spec["before"]))
    with pytest.raises(ValueError):
        paired_cases(stratum, exposed=[control["scene"]])


def test_both_panels_remain_independent():
    a, b = [paired_cases(s) for s in STRATA]
    assert {c["scene"] for c in a}.isdisjoint(c["scene"] for c in b)


def test_fault_missing_contact_and_absent_dispatch_do_not_disappear():
    cases = materialize("friction_reverse")
    records = {}
    for case in cases:
        rev = dict(dispatch_tick=100, response_tick=116)
        row = dict(events=dict(reverse=rev), reached=True, passed=True, motion=dict(fault=""))
        data = dict(target=row)
        if len(group(case)) == 3:
            data.update(contrast=dict(response_observed=True), constant=deepcopy(row), repeat=deepcopy(row))
        records[case["name"]] = data
    missed = next(v for v in records.values() if "contrast" in v)
    missed["target"].update(reached=False, passed=False, motion=dict(fault="body_envelope"))
    missed["target"]["events"]["reverse"].update(dispatch_tick=None, response_tick=None)
    missed["contrast"]["response_observed"] = False
    outcome = report(cases, records)
    assert outcome["primary"] == outcome["controls"] == outcome["reversals"] == 32
    assert outcome["passed"] == outcome["reached"] == outcome["sign_changed"] == 31
    assert outcome["aborted"] == 1 and outcome["material_response"] == 15
    assert not outcome["promote"]
    del missed["contrast"]
    with pytest.raises(ValueError):
        report(cases, records)
