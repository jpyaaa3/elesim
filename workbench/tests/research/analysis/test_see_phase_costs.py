from workbench.research.analysis.see_phase_costs import evaluate, phase_times


def test_repeat_parking_sums_only_executed_intervals():
    phases = ["transport", "move_grasp", "reacquire", "move_grasp", "reacquire"]
    times = [2, 4, 7, 13, 17]
    events = [dict(phase=p, time_s=t) for p, t in zip(phases, times)]
    assert phase_times(events) == {"transport": 2., "move_grasp": 7.}


def test_held_out_campaign_never_supplies_its_own_scale():
    rows = {key: dict(campaign=group, home_profile=key, prior_rtf=None, parking=[base, actual])
            for key,group,base,actual in [('a','one',1,500),('b','one',2,500),('c','two',2,4)]}
    result = evaluate(rows, "parking")["held_out"]
    assert result['a']['scaled'] == 2 and result['b']['scaled'] == 4
    assert result['a']['training_campaigns'] == 1
