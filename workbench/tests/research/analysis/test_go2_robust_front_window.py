from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_front_window import window
from workbench.research.experiments.go2_repair_finish import RepairFinish


@pytest.mark.parametrize('leg',[0,1])
@pytest.mark.parametrize('yaw',[-1.5,0.,1.2])
@pytest.mark.parametrize('speed,roll,rate',[(.12,.04,.1),(.27,.13,.5),(-.1,.01,-.2)])
def test_roll_window_matches_existing_equation(leg,yaw,speed,roll,rate):
    sign=2*leg-1
    x=np.zeros(52)
    x[3:6]=[sign*roll,0.,yaw]
    x[6:8]=-sign*speed*np.array([-np.sin(yaw),np.cos(yaw)])
    x[9]=sign*rate
    obj=SimpleNamespace(leg=leg,front_ticks=10,swing_ticks=24)
    s=SimpleNamespace(rpy=x[None,3:6],omega=x[None,9:12],world_velocity=x[None,6:9],
                      feet=np.zeros((1,4,3)),pos=np.array([[0.,0.,.31]]))
    available=window(x,.31,leg)
    assert (available is None)==(speed<0)
    assert (24 if available is None else min(24,max(10,available)))==RepairFinish._roll_window(obj,s)
