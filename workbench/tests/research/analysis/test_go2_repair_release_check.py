"""Scope the brake-only check to the changed subset of the existing screen."""
from collections import Counter

from workbench.research.analysis.go2_repair_release_check import cases
from workbench.research.experiments.go2_repair_training_plan import launch_tests, release_sweep, screening


def test_unmodified_views_on_forward_guard_check():
    brake=dict(mode='transfer',power=4.5,roll_guard=True,swing_window=6)
    plan=list(cases(brake))
    registered={c['name']:c for c in [*screening(),*screening(measured=True)]}
    assert len({c['name'] for c in plan})==20
    assert Counter(c['path'] for c in plan)=={'trained':16,'fixed':4}
    assert Counter(c['key'] for c in plan)=={'WQ':10,'WE':10}
    for c in plan:
        before=registered[c['name'].removeprefix('guard-')]
        assert dict(c,film=False,name=before['name'],event_stop=before['event_stop'])==before
        assert c['event_stop']==brake
        if 'correction' in c:
            assert c['correction']['weights'].startswith('/out/observed/train/')


def test_controlled_dithers_change_only_braking():
    plan=list(release_sweep())
    assert len(plan)==24
    for c,d in zip(plan[::2],plan[1::2]):
        assert c['event_stop']!=d['event_stop']
        assert c==dict(d,name=c['name'],event_stop=c['event_stop'])
    a=list(launch_tests({},False))
    b=list(launch_tests({},True))
    assert len(a)==len(b)==9
    for c,d in zip(a,b):
        assert c==dict(d,name=c['name'],event_stop=c['event_stop'])
        assert 'verify_departure' not in c['event_stop']
        assert d['event_stop']['verify_departure']


def test_evaluation_versions_keep_same_forward_stabilizer():
    from workbench.research.experiments.go2_repair_evaluation import controller, EVALUATED
    base=dict(key='WE')
    before=controller(base,'D0')
    assert 'event_stop' not in before and 'correction' not in before
    fixed=controller(base,'D2')
    assert fixed['event_stop']['verify_departure'] and fixed['event_stop']['swing_window']==6
    assert fixed['event_stop']['roll_guard']
    for path in EVALUATED.values():
        learned=controller(base,'D2',path)
        assert learned.pop('correction')['weights']==path
        assert fixed==learned
