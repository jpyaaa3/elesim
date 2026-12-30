"""Exercise the production SimMover and both physical arm imports on CPU."""
from pathlib import Path
import sys

import genesis as gs
import numpy as np

from elesim_sim.robot.arm.gear_chain import GearedModel, bind_gears
from elesim_sim.runtime import JointLimit, SimMover, SimParam, _make_urdf_morph

ROOT = Path(__file__).resolve().parents[3]
NAMES = ['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)]


def main(mounted, profile):
    from genesis.engine.solvers.rigid.rigid_solver import qd_to_torch
    from elesim_sim.robot.arm.xm540 import MotorSettings, AMP
    gs.init(backend=gs.cpu, logging_level='warning',seed=0)
    params=SimParam(dt=.01,substeps=4)
    source=ROOT/'payload/data/models/assemblies/zed-mini'/('robot.physics.urdf' if mounted else 'arm.physics.urdf')
    model=GearedModel(source,NAMES)
    scene=gs.Scene(show_viewer=False,sim_options=gs.options.SimOptions(dt=params.dt,substeps=params.substeps))
    arm=scene.add_entity(_make_urdf_morph(str(model.path),(0.,0.,1.),(0.,0.,0.),fixed=True,
                                          merge_fixed_links=not mounted))
    bind_gears(arm,NAMES,params)
    wall = scene.add_entity(gs.morphs.Box(pos=(.595 + (.315 if mounted else 0.),0.,1.),size=(.05,1.,1.2),fixed=True))
    scene.build()
    mover=SimMover(arm,params,JointLimit(-90,90,36),10,motor_settings=MotorSettings(profile),linear_joint_name="j_plate_housing",
                   roll_joint_name="j_housing_wedge",bend_joint_names=NAMES)
    mover.set_4dof_instant(-.1,0.,0.,0.)
    readings=[]
    currents=[]
    motor=mover.motors
    indices=[arm.dof_start+i for i in mover._actuator.motor_dofs]
    def step():
        scene.step()
        torque=qd_to_torch(arm.solver.dyn_state.dofs.qf_applied,transpose=True).cpu().numpy().reshape(-1)[indices]
        currents.append(np.abs(torque)/motor.effort_per_amp)
    for i in range(180):
        before=mover.get_dofs_position()
        mover.control_4dof(-.1,0.,.07,.04)
        np.testing.assert_array_equal(mover.get_dofs_position(),before)
        step()
        readings.append(mover.get_dofs_position()[mover.bend_indices()].reshape(2,5))
    q=np.array(readings)
    spread=np.max(np.ptp(q,axis=2))
    print("mounted",mounted,"spread rad",spread,"initial/final",q[[0,-1]])
    assert np.isfinite(q).all() and spread<.001
    assert np.max(abs(q[0]))<.03 and np.min(q[-1].mean(axis=1))>.02
    assert not np.allclose(q[-1].mean(axis=1),[.07,.04],atol=.0001)
    # Move the wall inward after the free hold so both profiles reach it despite gravity.
    wall.set_pos((.555 + (.315 if mounted else 0.),0.,1.))
    hits = 0
    for _ in range(260):
        mover.control_4dof(0.,0.,.07,.04)
        step()
        q = mover.get_dofs_position()[mover.bend_indices()].reshape(2,5)
        assert np.isfinite(q).all()
        spread = max(spread, np.ptp(q,axis=1).max())
        contacts = arm.get_contacts(with_entity=wall,is_padded=True)
        hits += int(contacts["valid_mask"].any().item())
    print("wall contact ticks",hits,"peak node spread deg",np.rad2deg(spread))
    assert hits > 0 and spread < .001
    peaks = np.max(currents,axis=0)
    print(profile,"peak mA",peaks*1000,"hold mA",np.mean(currents[155:180],axis=0)*1000)
    assert np.all(peaks <= np.array(motor.settings.current_raw)*AMP+1e-5)


if __name__=='__main__':
    main('--mounted' in sys.argv,'compliant' if '--compliant' in sys.argv else 'normal')
