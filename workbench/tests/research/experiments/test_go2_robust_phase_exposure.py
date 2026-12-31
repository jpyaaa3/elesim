import numpy as np
import pytest

from workbench.research.analysis.go2_robust_phase_exposure import interval
from workbench.research.analysis.go2_robust_phase_generalization import predict, summary


def test_release_loads_can_reverse_even_when_decision_does_not():
    def trajectory():
        return {k:np.zeros((4,2)) for k in ('arm_target','rl_clock','force','domain_gyro_noise')}, np.zeros((9,14))
    a,b = trajectory(),trajectory()
    a[1][4,10] = b[1][4,10] = 40.
    b[1][8,11] = 60.
    r = interval(a,b,4,8,[.4,.2])
    assert r['identical'] and r['same_walk'] and r['split_release'] and not r['decision']
    a[0]['rl_clock'][3,0] = 1
    a[1][4,10:12] = [0.,40.]
    r = interval(a,b,4,8,[None,.2])
    assert not r['identical'] and r['first_difference']['rl_clock']==3
    assert not r['split_release'] and r['same_walk'] and r['decision'] is None


def test_both_stopping_times_removed_before_either_prediction():
    old = np.zeros((1,1))
    data = [(i,0,np.ones(1),g,0.) for i,g in [(0,2.),(0,2.),(1,-1.),(1,-1.)]]
    rows = predict(data,old,old,np.array([[2./4.5]]))
    assert [r['excluded'] for r in rows] == [False,False,True,True]
    for r in rows:
        r.update(pass_diff=int(np.sign(r['gain'])))
    assert summary(rows)['excluded']['outcome_delta']==-2
    with pytest.raises(AssertionError):
        predict(data,old,old,old)


def test_only_second_placement_can_read_specialized_row(tmp_path):
    from workbench.research.experiments import go2_robust_scoped_placement as scope
    ctx = scope.ctx
    base = np.arange(np.prod(ctx.SHAPE),dtype=float).reshape(ctx.SHAPE)
    expanded = scope.expand(base)
    previous = ctx.head
    options = []
    for command in ((1,0,0,1,0),(0,1,0,1,0),(0,0,1,1,1),(0,0,1,1,-1)):
        for ch in range(7):
            for swing in (range(1,5) if ch==4 else [0]):
                x = np.zeros(ctx.SHAPE[1])
                x[1:6] = command
                if swing:
                    x[-4:-1] = swing/4.,1.,-1.
                options.append((x,ch,swing,ctx.head(ch,x)))
    with scope.active():
        expanded[len(ctx.DECISIONS)-1::len(ctx.DECISIONS)] = -1.
        for x,ch,swing,h in options:
            np.testing.assert_array_equal(expanded[ctx.head(ch,x)],-1. if swing==2 else base[h])
        model = tmp_path/'policy.npz'
        digest = ctx.save(model,expanded,expanded,3)
        np.testing.assert_array_equal(ctx.load(model,digest)[0],expanded)
        with pytest.raises(RuntimeError):
            with scope.active():
                pass
    assert ctx.head is previous
    with pytest.raises(ValueError):
        ctx.load(model,digest)
