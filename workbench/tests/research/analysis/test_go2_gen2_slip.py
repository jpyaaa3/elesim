import numpy as np
from scipy.spatial.transform import Rotation
from workbench.research.analysis.go2_gen2_slip import bottom_motion, onset
from workbench.research.analysis.go2_gen2_arm_inertia import instantaneous, jacobians


def test_rolling_and_sliding_offset_sphere():
    angles=np.arange(7)*.08
    r=Rotation.from_euler("y",angles)
    q=r.as_quat()[:,[3,0,1,2]][None,:,None,:]
    center=np.zeros((7,3))
    center[:,0]=angles*.022
    offset=[-.002,0.,0.]
    position=(center-r.apply(offset))[None,:,None,:]
    np.testing.assert_allclose(bottom_motion(position,q,offset,.022),0.,atol=1.e-14)
    position[0,:,0,1]=np.arange(7)*.0004
    delta=bottom_motion(position,q,offset,.022)[0,:,0]
    x=np.arange(6)
    r=onset(delta,x*0+12,x*.1,x)
    assert r["sustained"]["tick"]==0 and r["cumulative_mm"]["tick"]==2
    assert onset(delta,np.array([12,12,5,12,12,12]),x*.1,x)["sustained"] is None


def test_free_vertical_slider_removes_only_child_weight():
    xml="""<robot><joint name="a" type="prismatic"><parent link="root"/><child link="arm"/>
    <axis xyz="0 0 1"/></joint><joint name="fixed" type="fixed">
    <parent link="arm"/><child link="hand"/></joint></robot>"""
    pos=np.zeros((3,3))
    pos[:,0]=[0.,.1,.2]
    lin,ang=jacobians(xml,["a"],["root","arm","hand"],pos,np.tile(np.eye(3),(3,1,1)),pos)
    args=(np.array([10.,1.,2.]),np.zeros((3,3,3)),pos,lin,ang)
    hold,loss=instantaneous(*args)
    np.testing.assert_allclose(hold,[29.43])
    np.testing.assert_allclose(loss,[0.,0.,-29.43,0.,4.905,0.])
    np.testing.assert_allclose(instantaneous(*args,effort=hold)[1],0.,atol=1.e-12)
