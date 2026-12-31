"""Exercise the actual staged subclass against the original taper."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from workbench.research.support.go2_gen2_deadline_short_front import PATCH
from workbench.research.experiments import go2_gen2_turn_support as original
from workbench.research.experiments.go2_gen2_stance_taper import turn_transfer


class Parent:
    variant='transfer'
    departing=[1,2]
    verify_departure=True
    swing_window=6
    release_offset=2
    power=4.5

    def prepare_release(self,s):
        pass

    def ramp_factor(self,n):
        return .1


def controller():
    marker='    class SupportedTurn(parent):'
    source=Path(original.__file__).read_text()
    assert source.count(marker)==1
    namespace={}
    exec(source.replace(marker,marker+PATCH),namespace)
    return namespace['supported_turn'](turn_transfer(Parent))()


@pytest.mark.parametrize('reach,load,speed,rate,enabled',[
    (.05,25.,.8,.8,True),(.05,25.,.8,-.8,True),(.05,5.,.8,.8,False),
    (.12,25.,.8,.8,False),(.05,25.,.49,.8,False),(.05,25.,.8,.25,False)])
def test_first_release(reach,load,speed,rate,enabled):
    brake=controller()
    sample=SimpleNamespace(rpy=np.zeros((1,3)),pos=np.zeros((1,3)),
                            loads=np.array([[125.,40.,load,40.]]),
                            world_velocity=np.array([[speed,0.,0.]]),
                            omega=np.array([[0.,0.,rate]]),
                            feet=np.array([[[.22,0.,0.],[reach,0.,0.],[-.3,0.,0.],[-.2,0.,0.]]]))
    brake.prepare_release(sample)
    assert brake.soft_taper is enabled
    if enabled:
        ramp=np.array([brake.ramp_factor(t) for t in range(25)])
        assert ramp[0]==1. and ramp[-1]==0. and np.all(np.diff(ramp)<=0.)
    else:
        assert brake.ramp_factor(4)==.1
