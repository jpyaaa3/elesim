"""Guard the separation between a paired public check and a promotion."""
from copy import deepcopy

import pytest

from workbench.research.analysis.go2_gen2_aligned import summarize
from workbench.research.analysis.go2_gen2_screen_report import METRICS
from workbench.research.analysis.go2_gen2_shortlist import ROLES
from workbench.research.support.go2_gen2_screen import build, BLOCKS


def panel():
    row = dict.fromkeys(METRICS, 0.)
    row.update(initial_hash="a", command_hash="b", environment_hash="c",
               status="PASS", effect=dict(applied=True, next_tick=True))
    scores = {str(k):{tag:deepcopy(row) for tag in ROLES} for k in range(16)}
    roles = {tag:dict(passed=16, lost_base=[], lost_off=[], unsafe=[]) for tag in ROLES}
    return scores, roles


def test_both_seeds_and_retention_required():
    scores, roles = panel()
    prior = deepcopy(scores)
    result = summarize(scores, prior, roles)
    assert result["retained"] and not result["promote"]
    for tag in ("dr226101","dr226102"):
        roles[tag]["unsafe"] = ["2"]
        assert not summarize(scores, prior, roles)["retained"]
        roles[tag]["unsafe"] = []
        for s in scores.values():
            s[tag]["effect"]["next_tick"] = False
        assert not summarize(scores, prior, roles)["retained"]
        scores = deepcopy(prior)
        scores["0"][tag]["status"] = "FAIL"
        assert not summarize(scores, prior, roles)["retained"]
        scores = deepcopy(prior)


def test_reject_changed_commands_and_unregistered_panel(tmp_path):
    scores, roles = panel()
    other = deepcopy(scores)
    other["1"]["dr226102"]["command_hash"] = "d"
    with pytest.raises(ValueError,match="command_hash"):
        summarize(scores, other, roles)
    p = tmp_path/"arm16/plans/public.json"
    p.parent.mkdir(parents=True)
    p.write_text("[]")
    with pytest.raises(ValueError,match="aligned panel"):
        build(p, BLOCKS)


def test_first_stand_is_not_stable_stand():
    import numpy as np
    from workbench.research.analysis.go2_gen2_exploration_delta import timeline

    rows = np.zeros((231, 10))
    rows[10:13,9] = 1
    rows[20:,9] = 1
    assert timeline(rows, 10) == dict(first=1, stable=10, continuous=211, revoked=[3])
    rows[-1,9] = 0
    assert timeline(rows, 10)["stable"] is None
    with pytest.raises(ValueError):
        timeline(rows[:-1], 10)


def test_partial_stage_one_rejection():
    from dataclasses import replace
    from workbench.research.analysis.go2_gen2_panels import Panel, Measurement
    from workbench.research.analysis.go2_gen2_development import summarize
    row = Measurement("s","WQ","axis","h",True,True,5.,0,0,(True,)*220,False,False)
    other = replace(row,scene="u",direction="DE",stratum="switch")
    def report(*items):
        return summarize(Panel(1,"A","bundle",items))
    assert not report(row,other)["stop"]
    assert report(row,other)["missing"] == 62
    for item in (replace(other, direction="WQ"), replace(other, stratum="axis"),
                 replace(other, previously_passed=True),replace(other, applied=False),
                 replace(other, success=True, stand=(True,False)+(True,)*218)):
        assert report(row,item)["stop"]


def test_model_identity_uses_weights_and_physics():
    from workbench.research.analysis.go2_gen2_development import identities

    inputs = {tag:{".":{"sha256":str(i)*64}} for i,tag in enumerate(BLOCKS)}
    original = identities(inputs)
    inputs["dr226102"]["."]["sha256"] = "d"*64
    assert identities(inputs)[226101] == original[226101]
    assert identities(inputs)[226102] != original[226102]
    inputs["engine"] = {"example":"changed"}
    assert identities(inputs)[226101] != original[226101]
    inputs["dr226102"] = inputs["dr226101"]
    with pytest.raises(ValueError, match="reused actor checkpoint"):
        identities(inputs)


def test_retention_distinguishes_late_foot_placement_from_joint_extension():
    import json
    import numpy as np
    from workbench.research.analysis.go2_gen2_retention import detail

    rows = np.zeros((231,59))
    rows[11:143,50] = .011
    rows[:,28:32] = -1.5
    rows[40,31] = -.9
    result = detail({"case":json.dumps({"n":10}),"rows":rows},{"feet":np.zeros((4,3))})
    assert result["last_xy_bad"] == 132
    assert result["mm_at_121"] == [0,0,11,0]
    assert result["calf_tick"] == 40 and result["calf_leg"] == "RR"
