import pytest

from workbench.research.analysis.arm_scan_compare import compare


def records(views=20):
    rows=[{'episode':i,'kind':'box','views_attempted':views,'accepted':False,
           'fused':{'recall_5mm':.55,'surface_p95_mm':3.,'dimension_error_mm':[2.,3.,4.]}}
          for i in range(6)]
    return {'episodes':rows,'collision_audit':{'accepted':True}}


@pytest.mark.parametrize("metric, worse", [
    ("recall_5mm", .48), ("surface_p95_mm", 4.1), ("dimension_error_mm", [2., 6.1, 4.]),
])
def test_fewer_views_cannot_hide_a_worse_shape(metric, worse):
    baseline, candidate = records(), records(5)
    assert compare(baseline, candidate)["accepted"]
    candidate["episodes"][2]["fused"][metric] = worse
    result = compare(baseline, candidate)
    assert not result["accepted"], result
    assert result["capture_reduction_fraction"] == .75
    assert not result["episodes"][2]["paired_quality_preserved"]


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_success_requires_actual_motion_collision_audits(side):
    pair = {"baseline": records(), "candidate": records(5)}
    pair[side]["collision_audit"]["accepted"] = False
    result = compare(**pair)
    assert not result["collision_pass"]
    assert not result["accepted"], result


def test_total_reduction_cannot_hide_one_unimproved_episode():
    candidate = records(5)
    candidate["episodes"][2]["views_attempted"] = 20
    result = compare(records(), candidate)
    assert result["capture_reduction_fraction"] > 0
    assert not result["accepted"], result
