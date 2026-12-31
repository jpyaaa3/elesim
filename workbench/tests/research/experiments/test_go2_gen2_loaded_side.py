import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_loaded_side import second


@pytest.mark.parametrize("mirror",[False,True])
def test_loaded_front_foot(mirror):
    j=np.arange(4)^int(mirror)
    sign=-1 if mirror else 1
    def choose(loads=(97,35,38,24),span=(83,41,119,4),margin=(-115,32,-32,64),
               roll=-.064,omega=-.08,first=3,proposal=0):
        return second(j[first],j[proposal],np.array(loads)[j],np.array(span)[j],
                      np.array(margin)[j],roll*sign,omega*sign)
    assert choose()==j[2]
    for change in (dict(loads=(97,35,38,5)),dict(loads=(73,35,38,24)),
                   dict(roll=0.),dict(omega=.01),dict(span=(119,41,119,4)),
                   dict(margin=(-32,32,-32,64)),dict(first=2),dict(omega=np.nan)):
        assert choose(**change)==j[0]
    assert choose(proposal=2)==j[2]
