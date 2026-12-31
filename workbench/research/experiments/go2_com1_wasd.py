"""Isolated 100 Hz WASD incident probes. No DDS, no learned research overrides."""
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np


def command(key):
    if key.startswith('shift_'):
        return (0.,0.,0.)
    return (.8*(('W' in key)-('S' in key)), .35*(('A' in key)-('D' in key)),
            .8*(('Q' in key)-('E' in key)))


def schedule(sequence):
    return [key for key, ticks in sequence for _ in range(ticks)]


def run():
    import elesim_sim
    root = Path(__file__).parent
    elesim_sim.__path__.insert(0, str(root/'sim'))
    from elesim_sim.robot.go2 import mppi_cuda
    # The installed laptop runs the reference XLA scorer. Use that implementation
    # on the A6000 as well, with the same horizon, samples, iterations and seed.
    mppi_cuda.supported = lambda *args: False
    import go2_flat_ab as ab
    from elesim_sim import runtime, control_state
    from elesim_sim.robot.go2.home_gait import controller, diagonal
    from elesim_sim.robot.go2 import pympc_controller as pympc
    from elesim_protocol import default_start_sim_q
    import go2_compound_trial as trial
    trial.ab = ab
    cfg = ab.load_app_config('/opt/elesim/config/config.yaml', mode='remote')
    plant = ab.build_scene(seed=42)
    scene, robot, legs, _, arms, drive, _ = plant
    c = drive._controller
    solver = c._solver._solver
    assert (solver.samples,solver.iterations,solver.horizon,solver.dt,c._dt)==(4096,4,12,.02,.01)
    assert solver._batch_score is None and c._config.gpu_seed==42 and drive._flat_cts is None
    for module in [runtime, control_state, controller, pympc, diagonal]:
        path = Path(module.__file__)
        assert root in path.parents, path
        print('PINNED', path, sha256(path.read_bytes()).hexdigest())
    print('CONFIG', c._config)
    gait = controller.HomeGait(robot, ab.trial_floor, drive._leg_dof_idxs)
    observer = copy(gait)
    audit = trial.Audit(robot, legs, c)
    observations = []
    update = pympc.ContactGatedGait.update

    def record(self, *args, **kw):
        before = self.confirmed.copy()
        try:
            return update(self,*args,**kw)
        finally:
            if self is c._contact_gait:
                observations.append(np.stack([self.observed_normal, self.observed_heights,
                    before, self.confirmed, self.search, self.contact_age, self.missing_age,
                    self.load, self._swinging, self.loss_age]))
    pympc.ContactGatedGait.update = record
    inference = []
    predict = diagonal.predict

    def logged(*args, **kwargs):
        inference.append(1)
        return predict(*args, **kwargs)
    diagonal.predict = logged
    q0 = default_start_sim_q(cfg.mapping_config)
    initial = [q0.linear_m,q0.roll_rad,q0.theta1_rad,q0.theta2_rad]
    np.testing.assert_allclose(initial,[-.1065,0,np.deg2rad(-19),np.deg2rad(27)],atol=1e-8)
    spec = json.loads((root.parent/'plans/wasd.json').read_text())
    for test in spec:
        target = initial if test['arm']=='initial' else ab.POSES['home']
        drive._home_gait = None
        gait.clear()
        drive._gait_arm_home = False
        drive._gait_moving = False
        solver.seed = 42
        ab.reset_case(*plant,target)
        mover = runtime.SimMover(robot, cfg.sim_param, cfg.joint_limit, 10, 5,
            linear_joint_name='j_plate_housing', roll_joint_name='j_housing_wedge',
            bend_joint_names=['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)],
            control_mode='ideal', mapping_cfg=cfg.mapping_config)
        mover.set_4dof_instant(*target)
        drive._home_gait = gait if test['auto'] else None
        k = -180
        mailbox = control_state.SimulationStateSource(cfg.mapping_config, clock=lambda: k*.01,
                                                      home_gait_enabled=True)
        keys = schedule(test['sequence'])
        trace, contacts, state, modes, writes = [], [], [], [], []
        demands = []
        poses = []
        error = ''
        audit.reset()
        for k in range(-180,len(keys)):
            key = keys[k] if k>=0 else ''
            if k>=0 and (k%5==0 or key!=keys[k-1]):
                vx,vy,wz = command(key)
                source = 'teleop-'+key if key.startswith('shift_') else 'go2_teleop'
                mailbox.apply_target(dict(command='target',go2_vel=[vx,vy,wz],source=source))
            u, req, seq, segment, circle = mailbox.gait_motion()
            assert tuple(u)==command(key)
            q = mover.measured_4dof_q()
            measured = np.array([q.linear_m,q.roll_rad,q.theta1_rad,q.theta2_rad])
            home = bool(np.all(abs(measured-ab.POSES['home']) <= [.001,.015,.015,.015]))
            if test['auto']:
                gait.receive(req,seq,segment,circle)
                if gait.active or req not in (None,'brake'):
                    drive._gait_arm_home = home
            drive.set_planar_velocity(*u)
            mover.control_4dof(*target)
            if k>=0:
                s=observer.sample()
                if k%4 == 0:
                    poses.append(np.column_stack([ab.array(robot.get_links_pos()).reshape(-1,3),
                                                  ab.array(robot.get_links_quat()).reshape(-1,4)]))
                state.append(np.r_[k,s.pos[0],np.rad2deg(s.rpy[0]),s.loads[0],s.feet.ravel(),
                                   s.world_velocity[0],s.omega[0],measured,u,s.q[0]])
            if k==0:
                assert drive.locomotion_stage=='stand' and not drive.fault_reason
            audit.begin(k)
            audit.owner=2
            observations.clear()
            inference.clear()
            phase = gait.phase
            start=time.monotonic()
            drive.step()
            elapsed=time.monotonic()-start
            if k>=0:
                assert len(observations)<=1 and audit.writes==1, (k,len(observations),audit.writes)
                contacts.append(observations[0] if observations else np.full((10,4),np.nan))
                shaped=c._cmd
                trace.append([k,home,audit.owner,int(audit.kind=='position'),len(inference),
                              c._sim_time,shaped.vx,shaped.vy,shaped.yaw_rate,c._walking_recovery,
                              elapsed,seq,audit.counts['submit'],getattr(c,'_stand_recovery',False)])
                modes.append([key,req or '',phase,gait.phase,drive.locomotion_stage,gait.reason or ''])
                writes.append(audit.output.copy())
                demands.append(np.stack([c._force_requested, c._forces,
                    c._forces * c._contact_gait.load[:,None] * c._torque_scale()]))
            if drive.fault_reason:
                error=str(drive.fault_reason)
                break
            scene.step()
            drive.capture_physics_contacts()
            if k>=-1:
                observer.capture_loads()
            # SimulationScene restores the ideal arm only after solved contacts are saved.
            mover.reapply_last_kinematic_pose()
        print('STATIONARY', test['name'], mover._stationary_hold, flush=True)
        mover._release_stationary_hold()
        print('RESULT',test['name'],len(state),error,flush=True)
        np.savez_compressed(Path('/out')/(test['name']+'.npz'),case=json.dumps(test),trace=trace,
                            state=state,contacts=contacts,modes=modes,writes=writes,fault=error,
                            demands=demands,poses=poses,links=[link.name for link in robot.links])


if __name__=='__main__':
    run()
