from types import SimpleNamespace
import numpy as np
import pytest
from workbench.research.experiments import go2_gen2_surface as live
from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM, criteria
from workbench.research.support.go2_gen2_stage_two_development import scene_id
from workbench.research.analysis.go2_robust_acceptance_trials import check_condition


def case(a=.65,b=.95):
    return dict(path="D2", key="WQ", n=420, tail=300, arm_diagnostics=True,
                gen2_surface=dict(before=a,after=b,offset_m=.5,normal=[1.,0.]))


class Foot:
    def __init__(self, name):
        self.name = name
        self.value = .8
        self.geoms = [self]
        self.calls = []

    def set_friction(self, value):
        self.value=value
        self.calls.append(value)

    def get_friction(self):
        return self.value


def setup(monkeypatch):
    feet={k:Foot(k) for k in live.FEET}
    bot=SimpleNamespace(get_link=feet.__getitem__)
    monkeypatch.setattr(live,"_forces",lambda *_:np.ones((4,3)))
    return feet,live.SurfaceTrace(case(), bot, object(), np.full(4,.8))


def observation(x):
    return SimpleNamespace(feet=np.column_stack((x,np.zeros((4,2))))[None])


def test_world_reentry_is_spatial_and_independent_per_foot(monkeypatch):
    links,trace=setup(monkeypatch)
    for tick,x in enumerate(([0.,0.,.6,.4],[.5,.49,.6,.4],[.4,.6,.6,.4])):
        trace.before(tick,observation(x))
        trace.after(tick)
    data=trace.export()
    np.testing.assert_array_equal(data["gen2_material"],
        [[.65,.65,.95,.65],[.95,.65,.95,.65],[.65,.95,.95,.65]])
    assert data["gen2_reaction"].shape==(3,4,3)
    assert [len(f.calls) for f in links.values()]==[3,2,1,1]


def test_physics_readback_and_tick_are_mandatory(monkeypatch):
    links,trace=setup(monkeypatch)
    with pytest.raises(ValueError):
        trace.after(0)
    s=observation(np.zeros(4))
    trace.before(0,s)
    with pytest.raises(ValueError):
        trace.export()
    trace.after(0)
    links["FL_foot"].value=.8
    with pytest.raises(AssertionError):
        trace.before(1,s)


@pytest.mark.parametrize("bad",[dict(before=.649),dict(after=1.),dict(before=np.nan),
                                dict(offset_m=np.inf),dict(normal=[0,0]),dict(normal=[1])])
def test_reject_outside_stage_three(bad):
    c=case()
    c["gen2_surface"].update(bad)
    with pytest.raises(ValueError):
        live.surface(c)


def test_no_double_application_or_grade_drift():
    flat=case(.8,.8)
    plain={k:v for k,v in flat.items() if k!="gen2_surface"}
    assert criteria(flat)==FLAT and criteria(case(.8,.95))==RANDOM
    assert scene_id(flat)==scene_id(plain)
    assert scene_id(case())!=scene_id(case(.65,.65))
    with pytest.raises(ValueError):
        live.surface(dict(case(),mu=.8))
    with pytest.raises(ValueError,match="different physical condition"):
        check_condition(case(),case(.65,.90),tail=300)
