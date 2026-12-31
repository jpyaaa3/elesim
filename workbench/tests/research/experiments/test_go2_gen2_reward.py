"""Check motion credit on fixed synthetic trajectories, never a promotion result."""
import numpy as np
import pytest

from workbench.research.experiments.go2_robust_reward import reward, landing_cost
from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM


def score(rules, *, speed=.8, delay=100, drag=False, clipped=False, flash=0,
          drift=False, tilt=0., yaw=0., old=False):
    release = 420
    n = release+rules.tail
    r = np.zeros((n+1,59))
    r[:,0] = np.arange(n+1)
    r[:release,56] = .8
    r[:,1] = np.minimum(release,r[:,0])*speed*.01
    r[:,6] = np.minimum(release,r[:,0])*np.degrees(yaw)*.01
    r[:,10:14] = 40.
    r[0,9] = 1
    r[1:release,4] = tilt
    r[release+delay+1:,9] = 1
    r[release+5:release+5+flash,9] = 1
    if drag:
        r[:,44] = r[:,1]
    if drift:
        r[release+1:,1] += .12
    targets = np.zeros((n,50))
    if clipped:
        targets[:release,2:14] = .1
        targets[:release,14:26] = .04
    return reward(r,np.full((n+1,4),.2),targets,fault=False,horizon=n,
                  placement_phases=np.full(n,"walk"),rules=None if old else rules).sum()


@pytest.mark.parametrize("profile",[FLAT,RANDOM])
def test_negative_controls(profile):
    normal = score(profile)
    for options in (dict(speed=0),dict(speed=.4),dict(drag=True),dict(clipped=True),
                    dict(delay=130),dict(flash=5),dict(drift=True),dict(yaw=.09)):
        assert score(profile,**options) < normal
    assert score(profile,flash=4) == pytest.approx(normal)
    assert score(profile,delay=profile.tail-profile.hold) > score(
        profile,delay=profile.tail-profile.hold+1)+17


def test_equal_settling_no_bonus_for_longer_observation():
    assert score(FLAT) == pytest.approx(score(RANDOM))
    assert score(RANDOM,old=True)-score(FLAT,old=True) == pytest.approx(3.2)
    assert score(RANDOM,speed=.7,tilt=14) > score(RANDOM,speed=.7,tilt=14,old=True)
    assert score(FLAT,delay=123) > score(FLAT,delay=123,old=True)+17


@pytest.mark.parametrize("rules",[FLAT,RANDOM])
def test_window_stays_at_registered_time_on_partial_rollout(rules):
    start = rules.tail-rules.hold
    states = np.zeros((start+1,59))
    states[:,14] = .02
    costs = landing_cost(states,np.full(len(states),"hold"),rules=rules)
    assert costs[-1] > 0 and not costs[:-1].any()


def paired_rows():
    case = dict(credit_version=2, split="train", path="D2", robust=dict(mode="gen2"),
                credit_mode="same_tick", branch="nom226101", stratum="arm",
                gen2_walk_support="gravity", n=420, tail=300)
    r = np.zeros((721,59))
    r[:,0] = np.arange(721)
    r[:420,56] = .8
    r[:,1] = np.minimum(r[:,0],420)*.008
    r[:,10:14] = 40
    r[0,9] = 1
    r[561:,9] = 1
    return case,r


def test_paired_nominal_observation_cannot_rescue_or_add_reward():
    from workbench.research.experiments.go2_gen2_credit_clock import training_reward
    c,r = paired_rows()
    def run(rows,case=c):
        n = len(rows)-1
        return training_reward(case,rows,np.full((n+1,4),.2),np.zeros((n,50)),
                               np.full(n,"hold"),False,n<720)
    result = run(r)
    assert not result[640:].any()
    assert result.sum()==pytest.approx(score(FLAT,delay=140))
    late=r.copy()
    late[561,9]=0
    assert result.sum() > run(late).sum()+17
    exit_after=r.copy()
    exit_after[701,9]=0
    assert run(exit_after)[700]==-18.
    for invalid in (dict(branch="dr226101"),dict(tail=220),dict(split="B"),
                    dict(events=[]),dict(credit_version=3),dict(gen2_impacts={})):
        with pytest.raises(ValueError):
            run(r,dict(c,**invalid))
    with pytest.raises(ValueError,match="command"):
        late[641,56]=.8
        run(late)


@pytest.mark.parametrize("field", ["gen2_impacts", "g2_onset_poses", "g2_impact_pose"])
def test_unregistered_impact_cannot_use_legacy_reward(field):
    import json
    from workbench.research.experiments.go2_robust_train import episode

    case = {"gen2_impacts": {}} if field == "gen2_impacts" else {}
    record = {"case": json.dumps(case)}
    if not case:
        record[field] = np.zeros(0)
    with pytest.raises(ValueError, match="impact"):
        episode(record, None, None)


def test_dynamic_pair_needs_full_300_ticks():
    from workbench.research.experiments.go2_gen2_credit_clock import training_reward
    c,r = paired_rows()
    c.pop("gen2_walk_support")
    c.update(branch="dr226101",dynamic=True,gen2_dynamic_support="carriage")
    def run(rows):
        n=len(rows)-1
        return training_reward(c,rows,np.full((n+1,4),.2),np.zeros((n,50)),
                               np.full(n,"hold"),False,n<720)
    assert run(r).sum()==pytest.approx(score(RANDOM,delay=140))
    assert run(r[:641]).sum() < run(r).sum()
