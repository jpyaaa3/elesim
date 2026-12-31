import json

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_rail_split import fingerprint, rail, registration


def test_reloaded_single_input_models_and_case_order(tmp_path):
    source=tmp_path/'ra03'
    folder=tmp_path/'ra05'
    for path in (source/'plans',source/'checks',folder/'plans'):
        path.mkdir(parents=True)
    rng=np.random.default_rng(20261222)
    w,v=rng.normal(size=(2,*rail.SHAPE))
    with rail.active():
        sha=rail.ctx.save(source/'plans/trained.npz',w,v,3)
    plan=source/'plans/ra03.json'
    plan.write_text(json.dumps([dict(name=f'sweep-{i}--trained',split='development',
                                    robust=dict(mode='context',sha256=sha),seed=i) for i in range(8)]))
    (source/'checks/contrast.json').write_text(json.dumps(dict(plan=fingerprint(plan))))
    rows=registration(folder,stage=True)
    assert rows==registration(folder) and len(rows)==16
    with rail.active():
        for i,c in enumerate(rows):
            pos=(i%2==i//2%2)
            assert c['seed']==i//2 and c['name'].endswith('--position' if pos else '--velocity')
            spec=c['robust']
            a,b,n=rail.ctx.load(folder/spec['path'].split('/trial/')[1],spec['sha256'])
            expected=w.copy()
            expected[:,rail.FEATURES.index('slide_mps_div_0.25' if pos else 'slide_m_from_home_div_0.12')]=0.
            np.testing.assert_array_equal(a,expected)
            np.testing.assert_array_equal(b,v)
            assert n==3
        model=folder/'plans/velocity.npz'
        model.unlink()
        rail.ctx.save(model,w,v,3)
    with pytest.raises(ValueError):
        registration(folder)
