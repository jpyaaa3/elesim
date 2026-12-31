import numpy as np

from workbench.research.analysis.go2_robust_first_descent import detect


def test_skip_stale_joint_report_and_use_capture_interval():
    x = np.zeros((7,52))
    x[2:,51] = [.053,.053,.041,.02,.02]
    phase = ['decel'] + ['place_RR']*6
    ticks = [0,1,2,2,4,5,6]
    k,leg,speed = detect(phase,x,ticks,0)
    assert (k,leg) == (4,3)
    np.testing.assert_allclose(speed,.6)
    assert detect(phase[:5],x[:5],ticks[:5],0) == (k,leg,speed)


def test_no_prediction_from_next_foot_or_loaded_descent():
    x = np.zeros((8,52))
    x[2:,45] = [.053,.041,.02,.02,.02,.02]
    x[:,13] = 6.
    x[5:,42] = [.05,.04,.03]
    assert detect(['decel']+['place_FR']*3+['place_FL']*4,x,list(range(8)),0) is None
