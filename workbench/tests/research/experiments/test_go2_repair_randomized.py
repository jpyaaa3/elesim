from collections import Counter

from workbench.research.experiments.go2_compound_domains import KEYS
from workbench.research.experiments.go2_repair_evaluation import additional
from workbench.research.experiments.go2_repair_randomized import combinations


def test_draws_do_not_use_training_friction_or_sensor_streams():
    from workbench.research.experiments.go2_repair_training_plan import common
    cert = dict(accepted=True)
    draws = list(combinations(cert))
    assert list(combinations(cert)) == draws
    train = [common(i, block, cert) for i in range(8) for block in range(1, 5)]
    for field in ('noise_seed','mu'):
        assert len({c[field] for c in draws}) == 32
        assert not {c[field] for c in draws} & {c[field] for c in train}
    assert Counter(c['key'] for c in draws) == Counter({k:4 for k in KEYS})
    for c in draws:
        assert (c['push']>0) == ('arm_certificate' in c)
        assert c['dynamic'] == (c['domain']=='X2')
        assert c['delay'] in (1,2) and c['gyro_sigma']>0


def test_extra_pairs_preserve_external_inputs_and_nominal_law():
    draws = list(combinations({'accepted':True}))
    for weights in (None,'/out/observed/train/1216112-plain-v4.pt'):
        groups = additional(draws,weights)
        for c in draws:
            lane = groups['blind'+c['domain']]
            cases = [r for r in lane if r['condition']==c['condition']]
            assert {r['path'] for r in cases} == {'D0','D2','diagnostic'}
            assert len(cases) == len({r['name'] for r in cases}) == 6
            assert len({r['correction']['weights'] for r in cases if 'correction' in r}) == 4
            for case in cases:
                assert all(case[k]==v for k,v in c.items())
                if case['path']=='D2':
                    assert case.get('correction',{}).get('weights') == weights
                if case['path']=='diagnostic':
                    assert ('correction' in case) == (case['diagnostic']!='fixed')
                assert bool(case.get('release_arm_servo')) == c['dynamic']
