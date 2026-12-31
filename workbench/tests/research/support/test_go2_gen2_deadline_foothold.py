from types import SimpleNamespace
import numpy as np
import pytest
from workbench.research.support import go2_gen2_deadline_foothold as f


class Brake:
    guarded = True
    leg = 2
    step = 0
    done = ()
    attitude = level = np.zeros(3)
    ref = dict(feet=np.array([[.2,0,0],[.2,0,0]]))
    margin = .01

    def _support(self, s, leg):
        return self.margin

    def _transfer(self, s):
        pass

    def _redirect(self, s, leg):
        self.leg = leg

    def command(self, s, tau):
        self._transfer(s)
        return tau


def state():
    return SimpleNamespace(feet=np.array([[[.19,0,0],[.11,0,0]]]),
                           pos=np.zeros((1,3)), rpy=np.array([[0.,.12,0.]]),
                           loads=np.array([[80.,30.,25.,18.]]))


@pytest.mark.parametrize("leg", [0,1])
def test_mirrored_and_local(leg):
    s, b, events = state(), Brake(), []
    if not leg:
        s.feet = s.feet[:,::-1]
    assert f.command(b,s,42,5,events) == 42
    assert b.leg == leg and np.shape(events) == (1,11)
    assert "_transfer" not in vars(b)


@pytest.mark.parametrize("field,value", [('leg',None),('margin',-.01),('step',1),
                                         ('done',[0]),('guarded',False),('margin',np.nan)])
def test_never_bypass_guard(field,value):
    b = Brake()
    setattr(b,field,value)
    assert f.choose(b,state()) is None


def test_insufficient_support_or_both_short():
    s = state()
    s.loads[0,2] = 5.
    assert f.choose(Brake(),s) is None
    s = state()
    s.feet[0,0,0] = .1
    assert f.choose(Brake(),s) is None
