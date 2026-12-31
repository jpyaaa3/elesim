import numpy as np

from workbench.research.analysis.go2_robust_transfer_refit import fit,evaluate


def example(before,after):
    def outcome(passed,walk,total):
        return dict(command='AQ',passed=passed,walk=walk,total=total,tracking=.04)
    return dict(draw=1,head=0,features=[1.],off=outcome(before,0.,1.),
                on=outcome(after,1.,-1.),delta={})


def test_only_both_pass_changes_return():
    init=(np.zeros((1,1)),np.zeros((1,1)))
    for a,b in [(True,False),(False,True),(False,False),(True,True)]:
        rows=[example(a,b)]
        w,v=fit(rows,init,False)
        alt,critic=fit(rows,init,True)
        assert w.item()<0
        if a and b:
            assert alt.item()>0 and critic.item()>0
        else:
            np.testing.assert_array_equal(alt,w)
            np.testing.assert_array_equal(critic,v)


def test_success_and_regression_are_counted_separately():
    models=dict(parent=np.zeros((1,1)),new=np.ones((1,1)))
    out=evaluate(models,[example(False,True),example(True,False)])['summary']
    assert out['new']['passed']==out['parent']['passed']==1
    assert out['new']['wins']==out['new']['losses']==1


def test_release_siblings_excluded_together():
    from workbench.research.analysis.go2_robust_transfer_influence import influence
    initial = (np.ones((1,1)),np.zeros((1,1)))
    rows = [dict(example(True,False),draw=i) for i in range(3)]
    groups = {0:1,1:1,2:2}
    first = influence(rows[:2],initial,groups)
    assert all(r['support']==0 and r['gaps']['excluded']==1 and r['gaps']['full']<0 for r in first)
    all_rows = influence(rows,initial,groups)
    assert [r['support'] for r in all_rows]==[1,1,2]
    assert all(r['gaps']['excluded']<0 for r in all_rows)
