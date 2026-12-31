from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_settle_span as span
from workbench.research.support import go2_gen2_deadline_register_span as registry


def sample(low, gap=.001):
    loads = np.full((1, 4), 42.)
    loads[0, 3] = low
    feet = np.zeros((1, 4, 3))
    feet[0, 0, 2] = gap
    return SimpleNamespace(feet=feet, loads=loads)


def test_rebound_not_single_touch_and_no_reach_increase():
    rule = span.Reach()
    raw = np.array([.02, .01, 0., .001])
    for load in [0., 6., 5., 12., 10.]:
        np.testing.assert_array_equal(raw, rule.limit(load, .001, raw))
    np.testing.assert_array_equal(raw, rule.limit(5., .01, raw))
    capped = rule.limit(0., .001, np.array([.06, .03, .0, .001]))
    np.testing.assert_allclose(capped, [.018, .008, 0., .001])
    for _ in range(15):
        capped = rule.limit(20., .001, raw)
    np.testing.assert_allclose(capped, [.003, .003, 0., .001])
    np.testing.assert_array_equal(rule.limit(20., .001, raw*0.), raw*0.)


@pytest.mark.parametrize("attrs", [dict(done=[1, 2]), dict(launch_pair=[1,2]),
                                    dict(search_hind=3), dict(floor_return="existing")])
def test_do_not_replace_existing_route(attrs):
    brake = SimpleNamespace(**dict({"done": [2,0,1]}, **attrs))
    hook = span.SettleSpan(None, None)
    hook.attach(brake, 1)
    assert getattr(brake,"floor_return",None) == attrs.get("floor_return")


def fixture():
    trace, norms = np.zeros((4, 6)), np.zeros((4, 9))
    trace[:, 0] = np.arange(4)
    obs = np.zeros((4, 52))
    obs[0, 0] = -.8
    hook = span.SettleSpan(trace, norms)
    brake = SimpleNamespace(done=[2,0,1,3])
    for k,load in enumerate([15., 8., 0.],1):
        sensed = sample(load)
        obs[k,12:16] = sensed.loads[0]
        obs[k,40:] = sensed.feet.ravel()
        hook.attach(brake, k)
        adjust = np.array([[.003,0.,-.004], [0.,0.,0.], [0.,0.,0.], [0.,0.,0.]])
        actual = brake.floor_return.apply(sensed, adjust)
        np.testing.assert_allclose(actual, adjust if k < 3 else .6*adjust)
    return dict(cts_settle_span=trace, cts_settle_norms=norms,
                robust_phase=np.array(["walk"]+["settle"]*3), robust_feedback=obs)


def test_replay():
    case = dict(name="off-x", ablate="off", scene=1, split="screen")
    cfg = ("settle-span", set(range(16)))
    z = fixture()
    span.verify(case,z,cfg)
    for key, i, value in (("cts_settle_span",1,0.), ("cts_settle_norms",5,.005),
                          ("robust_feedback",42,.012)):
        modified = deepcopy(z)
        modified[key][-1,i] = value
        with pytest.raises(AssertionError):
            span.verify(case,modified,cfg)
    for bad in (dict(split="sealed"), dict(name="actor-x"), dict(scene=17), dict(gen2_terrain={})):
        with pytest.raises(ValueError):
            span.verify(dict(case,**bad),z,cfg)
    z["robust_feedback"][0,0] = .8
    with pytest.raises(ValueError):
        span.verify(case,z,cfg)


def test_only_bound_trial_and_hook_can_change():
    control = dict(code=registry.BASELINE_CODE, inputs={}, plans=["a","b"],
                   spec=dict(seed=226102, roles="controls"),
                   modules={"go2_compound_trial.py":"a","actor.py":"frozen"})
    own = Path(span.__file__)
    item = dict(control, code="other", modules={**control["modules"],
                "go2_compound_trial.py":"b", own.name:registry.p.fit.pin(own)})
    registry.compare(item,control)
    item["modules"]["actor.py"] = "other"
    with pytest.raises(ValueError):
        registry.compare(item,control)
