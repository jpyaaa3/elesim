"""Replay the saved direct transport through Pilot and a fixed-base Genesis position arm."""
import json
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import genesis as gs
import numpy as np

from elesim_pilot.arm_trajectory import q_values
from elesim_pilot.mobile_manipulation.runtime import SimPorts
from elesim_sim.robot.arm.gear_chain import GearedModel, bind_gears
from elesim_sim.runtime import JointLimit, SimMover, SimParam


def main():
    model = Path(__file__).resolve().parents[3] / 'payload/data/models/assemblies/zed-mini/robot.physics.urdf'
    gs.init(backend=gs.cpu, logging_level='warning')
    scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=.01, substeps=4, gravity=(0, 0, 0)))
    scene.add_entity(gs.morphs.Plane())
    names = ['j_wedge_node0']+[f'j_node{i}_node{i+1}' for i in range(9)]
    geared = GearedModel(model,names)
    robot = scene.add_entity(gs.morphs.URDF(file=str(geared.path), pos=(0, 0, .30),
                                            fixed=True, merge_fixed_links=False))
    bind_gears(robot,names,SimParam(dt=.01,substeps=4))
    scene.build()
    mover = SimMover(robot, SimParam(dt=.01, substeps=4, bend_rate=.3, roll_rate=2.), JointLimit(-90, 90, 36), 10,
                     control_mode='position', linear_joint_name='j_plate_housing',
                     roll_joint_name='j_housing_wedge',
                     bend_joint_names=['j_wedge_node0'] + [f'j_node{i}_node{i+1}' for i in range(9)])
    start = np.array([-.03932875767350197, 1.527275800704956, -.27937707901000974, -.09780119061470031])
    goal = np.array([-.12, 0., -.593411945678072, .593411945678072])
    times = []
    for assisted in (False, True):
        scene.reset()
        mover.set_4dof_instant(*start)
        feedback = dict(q=start, sim_time=0.)
        ports = SimPorts.__new__(SimPorts)
        ports.return_linear_assist = assisted
        ports.feedback = SimpleNamespace(snapshot=lambda *_: dict(joint=feedback))
        ports.clock = lambda: feedback['sim_time']
        ports.route = lambda: ('sim', 'boot', 'lease')
        ports.model = SimpleNamespace(meta={'home': goal})
        ports.last_command, ports.last_send = None, 0.
        ports._summary = dict(arm_return=dict(strategy='direct'))
        command = dict(q=start)
        ports._send = lambda *_, **body: command.update(body)
        future = Future()
        future.set_result([start, goal])
        op = dict(phase='transport', started=0., grant=None, ownership=None, args={}, future=future)
        ports.operation = op
        peak = np.zeros(4)
        began = perf_counter()
        for tick in range(12000):
            if tick % 5 == 0:
                feedback.update(q=q_values(mover.measured_4dof_q()), sim_time=tick*.01)
                peak = np.maximum(peak, abs(feedback['q']-command['q']))
                if ports.poll(op) is not None:
                    break
            mover.control_4dof(*command['q'], linear_velocity_m_s=command.get('linear_velocity_m_s', 0.))
            scene.step()
        else:
            raise AssertionError(f'Home transport timed out: {assisted=}, {feedback=}, {command=}')
        times.append(feedback['sim_time'])
        assert np.all(abs(feedback['q']-goal) < [.001, .015, .015, .015])
        print(json.dumps(dict(assisted=assisted, sim_s=times[-1], wall_s=perf_counter()-began,
                              peak_tracking=peak.tolist(), final_q=feedback['q'].tolist())), flush=True)
    assert times[1] < times[0], f"expected faster assisted Home, unassisted={times[0]}s assisted={times[1]}s"


if __name__ == '__main__':
    main()
