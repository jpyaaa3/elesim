import numpy as np
import pytest

from workbench.research.analysis.go2_robust_short_response import metrics


@pytest.mark.parametrize('command',[(.8,0.,.8),(-.8,0.,-.8),(0.,.35,-.8),(0.,-.35,.8)])
def test_motor_window_in_body_frame_with_yaw_wrap(command):
    x,y,w=command
    rows=np.zeros((23,14))
    yaw=np.pi-.04+np.arange(21)*w*.01
    heading=(yaw[:-1]+yaw[1:])*.5
    rows[2:,6]=(np.rad2deg(yaw)+180)%360-180
    rows[3:,1]=np.cumsum(x*np.cos(heading)-y*np.sin(heading))*.01
    rows[3:,2]=np.cumsum(x*np.sin(heading)+y*np.cos(heading))*.01
    rows[2,12]=1.e5
    rows[3:,12:14]=10
    result=metrics(rows,2,command)
    assert result['tracking']==pytest.approx(1.)
    assert result['speed']==pytest.approx(1.)
    assert result['yaw']==pytest.approx(1.)
    assert result['rear_load']==20.
    with pytest.raises(ValueError):
        metrics(rows[:-1],2,command)
