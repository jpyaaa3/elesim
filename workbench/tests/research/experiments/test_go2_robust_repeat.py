from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_walk_exposure import exposure
from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_robust_repeat_plan import RepeatReplay, worker
from workbench.research.experiments.go2_robust_control import RobustControl
from workbench.tests.research.experiments.test_go2_robust_context import checkpoint, step


def candidate(tmp_path):
    path = tmp_path/'repeat.py'
    path.write_bytes(worker(Path(context.__file__).read_bytes()))
    spec = spec_from_file_location(context.__package__+'.repeat', path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ContextPolicy


def exercise(cls, spec):
    ctrl = RobustControl(spec)
    ctrl.actor = cls(spec)
    for k in range(128):
        loads = [80,5,5,80] if k//12%2 == 0 else [5,80,80,5]
        command = [.8,0.,.8] if k<64 else [.8,0.,-.8] if k<116 else [0.]*3
        step(ctrl,k,loads,command)
    return ctrl.export()


@pytest.mark.parametrize('sign', (1,-1,None))
def test_translation_choice_spans_transfers_but_resets_on_turn(tmp_path,sign):
    spec = checkpoint(tmp_path, [(0,8)])
    if sign:
        spec.update(explore=2, occurrence=1, noise=4, sign=sign)
    result = exercise(candidate(tmp_path),spec)
    replay = exercise(RepeatReplay,spec)
    for key in ('rl_options','rl_index','robust_targets','rl_clock'):
        np.testing.assert_array_equal(result[key],replay[key])
    options = result['rl_options']
    velocity = options[options[:,1]==2]
    np.testing.assert_array_equal(velocity[:,-1],[0,1,0,1])
    assert velocity[2,0] == 74 and velocity[3,2] == 1
    assert np.count_nonzero(options[:,1]==1)>4
    assert not (result['rl_index'][58:,2]>=0).any()
    counts=exposure(options,result['rl_index'],116)
    assert counts['translate']['count'] == 1+int(velocity[1,2])
    assert np.count_nonzero(options[:,4]==.5)==int(sign is not None)


def test_repeat_credit_has_one_draw_and_one_changed_head(tmp_path):
    import json
    from workbench.tests.research.experiments.test_go2_robust_actor import trajectory
    cls = candidate(tmp_path)
    initial = checkpoint(tmp_path)
    w = np.zeros(context.SHAPE)
    batch = []
    for sign in (1,-1):
        spec = dict(initial,noise=31,explore=2,occurrence=1,sign=sign)
        c = dict(n=50,tail=100,robust=spec,name=str(sign),key='WE',train_reserve=False)
        ctrl = RobustControl(spec)
        ctrl.actor = cls(spec)
        for k in range(150):
            loads = [80,5,5,80] if k//12%2==0 else [5,80,80,5]
            step(ctrl,k,loads,[.8,0.,-.8] if k<50 else [0.]*3)
        z=ctrl.export()
        writes=np.zeros((150,19))
        writes[:,0]=1.
        writes[:,7:]=z['robust_targets'][:,38:]
        r=trajectory()
        r[:50,58]=-.8
        z.update(rows=r,knee_z=np.full((151,4),.2),boot=True,prep=np.zeros(5),
                 attempts=[],fault='',write=writes,case=json.dumps(c))
        data=context.credit(z,w,w)
        assert data['active'].sum()==36
        batch.append((c,data))
    assert context.matched(batch)[1]==['','']
    _,_,fit=context.improve(batch,w,w)
    np.testing.assert_array_equal(np.flatnonzero(fit[:,0]),[8])
