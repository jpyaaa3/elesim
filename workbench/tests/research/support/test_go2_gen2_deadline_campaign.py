from copy import deepcopy

import pytest

from workbench.research.support.go2_gen2_deadline_campaign import compare, verdict, budget


def test_recovery_cannot_cancel_new_fault():
    old = {i:dict(scene=i,key=i,checkpoint='v10',updates=10,evidence=dict(gpu=1),
                  balance=True,stand=True,passed=i>0,fault='') for i in range(8)}
    new = deepcopy(old)
    new[0]['passed'] = True
    data = {k:compare(old,new) for k in ('1-parent','2-parent','1-off','2-off')}
    assert verdict(data) == 'review_only'
    new[1].update(passed=False, fault='body_envelope')
    data['1-off'] = compare(old,new)
    assert verdict(data) == 'stop'
    assert verdict({}) == 'incomplete'
    new[2]['checkpoint']='other'
    with pytest.raises(ValueError):
        compare(old,new)


def test_reserve_includes_full_private_runs():
    assert budget(216,216,232800) == 59052
    with pytest.raises(ValueError):
        budget(0,216,232800)


@pytest.mark.parametrize("issue", ["file", "seed", "fault"])
def test_independent_review_preserves_later_candidates(issue):
    from workbench.research.support.go2_gen2_deadline_review import review

    def scores(board, mode):
        rows = {i: dict(scene=i, key=i, checkpoint="v10", updates=10,
                        evidence=dict(gpu=board), balance=True, stand=True,
                        passed=i > 0, fault="") for i in range(8)}
        ref = dict(seed=226100+board, public=True, sealed=False, promote=False,
                   study="halfload", records=dict(parent=rows, off=deepcopy(rows)))
        trial = dict(deepcopy(ref), study=mode)
        trial["records"]["parent"][0]["passed"] = True
        if board == 2 and mode == "first":
            if issue == "file":
                raise FileNotFoundError("receipt")
            if issue == "seed":
                trial["seed"] -= 1
            if issue == "fault":
                trial["records"]["off"][2]["fault"] = "body_envelope"
        return ref, trial

    result = review({"modes": ["first", "second"]}, scores)
    assert result["first"]["decision"] == ("stop" if issue == "fault" else "incomplete")
    assert result["second"]["decision"] == "review_only"
    assert len(result["second"]["pairs"]) == 4
