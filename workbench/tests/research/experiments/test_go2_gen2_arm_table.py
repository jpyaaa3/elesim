from xml.etree import ElementTree as ET

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_payload import MODEL
from workbench.research.experiments.go2_gen2_arm_table import ARM_ORDER,compile_table


def test_linear_acceleration_and_causal_prefix():
    xml=MODEL.read_bytes()
    links=[l.get("name") for l in ET.fromstring(xml).findall("link")]
    n=len(links)
    info=dict(links=links,mass=np.zeros(n),tensors=np.zeros((n,3,3)),
              centers=np.zeros((n,3)),arm_names=ARM_ORDER)
    info["mass"][links.index("housing")]=2.
    q=np.array([[-.1,0.,-.5,.5],[-.0999,0.,-.5,.5],[-.0998,0.,-.5,.5],
                [-.0998,.0001,-.5,.5],[-.0999,.0003,-.4999,.5]])
    gravity,motion=compile_table(xml,info,q)
    np.testing.assert_allclose(gravity[:,0],np.tile([19.62,0.,0.],(5,1)))
    np.testing.assert_allclose(motion[:,0],[0.,2.,0.,-2.,-2.],atol=1.e-10)
    np.testing.assert_allclose(motion[:,1:],0.)
    info["mass"][links.index("gripper_base")]=1.
    gravity,motion=compile_table(xml,info,q)
    prior_g,prior_m=compile_table(xml,info,q[:4])
    np.testing.assert_array_equal(gravity[:4],prior_g)
    np.testing.assert_array_equal(motion[:4],prior_m)
    with pytest.raises(ValueError,match="order"):
        compile_table(xml,dict(info,arm_names=ARM_ORDER[::-1]),q)
