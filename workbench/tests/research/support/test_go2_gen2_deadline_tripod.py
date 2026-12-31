import numpy as np
import pytest
from types import SimpleNamespace as Obj
from workbench.research.support.go2_gen2_deadline_tripod import choose, command, score


@pytest.mark.parametrize("mirror", [False, True])
def test_second_step_requires_both_supports_and_less_load(mirror):
    loads = np.array([103., 55., 12., 23.])
    if mirror:
        loads = loads[[1, 0, 3, 2]]
    sample = Obj(loads=loads[None], rpy=np.array([[0., .12, 0.]]))
    rear = 2 if mirror else 3
    active = 0 if mirror else 1
    brake = Obj(guarded=True, done=[rear ^ 1], leg=active, step=0,
                _support=lambda s, i: .020 if i == rear else .018)
    assert choose(brake, sample)[0] == rear
    for change in (dict(guarded=False), dict(leg=None), dict(leg=rear),
                   dict(done=[]), dict(done=[rear ^ 1, active]), dict(step=1),
                   dict(_support=lambda s, i: .01), dict(_support=lambda s, i: -1.)):
        assert choose(Obj(**(vars(brake) | change)), sample) is None
    for i in range(4):
        old = loads[i]
        loads[i] = 5.
        assert choose(brake, sample) is None
        loads[i] = old
    loads[rear] = loads[active]
    assert choose(brake, sample) is None


class Brake:
    guarded = True
    done = [2]
    step = 0
    leg = None

    def _transfer(self, sample):
        self.leg = 1

    def _support(self, sample, leg):
        return .001*leg

    def _redirect(self, sample, leg):
        self.leg = leg

    def command(self, sample, tau):
        self._transfer(sample)
        return self.leg


def test_switch_is_scoped_to_one_command():
    sample = Obj(loads=np.array([[103.,55.,12.,23.]]), rpy=np.array([[0., .12, 0.]]))
    b, rows = Brake(), []
    assert command(b, sample, None, 1, rows, False) == 1
    assert command(b, sample, None, 2, rows, True) == 3
    assert len(rows)==1 and rows[0].shape == (11,)
    assert '_transfer' not in vars(b)
    assert b.command(sample, None)==1


def test_score_validates_float_leg_numbers_before_indexing(monkeypatch):
    from workbench.research.analysis import go2_gen2_deadline_bare as bare

    monkeypatch.setattr(bare, "score", lambda case, z, stand: "scored")
    loads = [103., 55., 12., 23.]
    log = np.array([[0., 2., 0., 3., .12, .018, .020, *loads]])
    feedback = np.zeros((1, 16))
    feedback[0, 12:16] = loads
    z = dict(cts_leg_order=log, robust_phase=["transfer"], robust_feedback=feedback)
    args = ({"scene": "test"}, z, {"test"}, None)
    assert score(*args) == "scored"
    for column, invalid in ((1, 2.5), (2, .5), (2, -.5), (2, -1.), (3, 3.5), (3, -1.), (3, 4.)):
        original = log[0, column]
        log[0, column] = invalid
        with pytest.raises(ValueError, match="unsupported redirect"):
            score(*args)
        log[0, column] = original
