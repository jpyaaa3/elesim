"""Replay leased DDS mailbox arrivals on a 100 Hz Sim clock with production gait routing."""
import json
import numpy as np
from time import perf_counter
from types import SimpleNamespace


def run(cases, out, cfg):
    import go2_flat_ab as ab
    import go2_compound_trial as trial
    from go2_gen2_physics import trajectory
    from elesim_protocol import SimMappingConfig
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.runtime import SimMover
    from elesim_sim.robot.go2.home_gait.controller import HomeGait

    trial.ab=ab
    out.mkdir(parents=True,exist_ok=True)
    resources=ab.build_scene()
    scene,robot,legs,names,arms,mpc,initial=resources
    c=mpc._controller
    impl=c._solver._solver
    if not (cfg.go2_locomotion_config.home_gait_enabled and
            (impl.samples,impl.iterations,impl.dt,impl.horizon)==(4096,4,.02,12)):
        raise ValueError("unexpected controller settings")
    gait=mpc._home_gait=HomeGait(robot,ab.trial_floor,mpc._leg_dof_idxs)
    mpc._gait_arm_home=False
    audit=trial.Audit(robot,legs,c)
    calls=[]
    def traced(fn,label):
        def observe(*args,**kwargs):
            calls.append(label)
            return fn(*args,**kwargs)
        return observe
    gait.actor=traced(gait.actor,"pivot")
    gait.planted_actor=traced(gait.planted_actor,"shift")
    diag=gait.diagonal_actor
    gait.diagonal_actor=SimpleNamespace(student_encoder=diag.student_encoder,actor=traced(diag.actor,"diagonal"))
    home=np.array(ab.POSES["home"])
    for case in cases:
        print("START",case["name"],flush=True)
        ab.reset_case(*resources,home)
        mover=SimMover(robot,cfg.sim_param,cfg.joint_limit,10,5,linear_joint_name='j_plate_housing',
                       roll_joint_name='j_housing_wedge',bend_joint_names=['j_wedge_node0']+
                       [f'j_node{i}_node{i+1}' for i in range(9)],control_mode='ideal',mapping_cfg=cfg.mapping_config)
        mover.set_4dof_instant(*home)
        robot.control_dofs_force(np.zeros(len(arms)),dofs_idx_local=arms)
        state=SimulationStateSource(SimMappingConfig(),clock=lambda:clock,home_gait_enabled=True)
        stream=case["gen2_stream"]
        events=stream["events"]
        index=0
        offset=stream.get("source_grid_start",0)
        origin=events[0]["t"]
        if offset:
            origin=stream["origin_ns"]+offset*10000000
        q=trajectory({"gen2_probe":case["roll"]}) if case["roll"] else None
        rows=[]
        history=[]
        outputs=[]
        measurements=[]
        stance=[]
        stop_ticks=[]
        audit.reset()
        for k in range(-180,stream["steps"]):
            audit.begin(k)
            calls.clear()
            t=perf_counter()
            while index<len(events) and events[index]["tick"]==k:
                e=events[index]
                clock=(e["t"]-origin)/1e9
                state.apply_target(e["body"])
                if json.loads(json.dumps(state.gait_motion()))!=e["effective"]:
                    raise ValueError("effective command diverged")
                index+=1
            clock=k*.01
            u,request,seq,segment,circle=state.gait_motion()
            i=max(0,min(300,k-case["start"]))
            target=home if q is None else q[i]
            mover.control_4dof(*target,timed_velocity=None if q is None else (target-q[max(i-1,0)])/.01)
            mpc.set_arm_q_for_metrics(tuple(target))
            if case.get("stop_replay") and index:
                from go2_gen2_stop import bounded_stop
                # The public counterfactual assumes a live lease and no emergency.
                # Only a local zero-speed landing may replace a timed-out request.
                decision=bounded_stop((u,request,seq,segment,circle),lease_live=True,safety_stop=False,
                    active=gait.active,last=events[index-1],now_ns=origin+k*10000000)
                if decision[1]!=request:
                    stop_ticks.append(k)
                gait.receive(*decision[1:])
            else:
                gait.receive(request,seq,segment,circle)
            mpc._gait_arm_home=bool(np.all(abs(ab.array(robot.get_dofs_position(
                dofs_idx_local=[arms[i] for i in (0,1,2,7)]))-home)<=[.001,.015,.015,.015]))
            mpc.set_planar_velocity(*u)
            a=perf_counter()
            mpc.step(mpc.read_walk_snapshot())
            b=perf_counter()
            if mover._ideal_step_start is None:
                scene.step()
            else:
                mover.step_moving_ideal_arm(scene,{})
            d=perf_counter()
            mpc.capture_physics_contacts()
            # Record the solved step before arm restoration clears contacts.
            if k>=0:
                if not (gait.phase=='entry' or gait.active):
                    old=gait.solved_loads
                    gait.capture_loads()
                    solved=gait.solved_loads
                    gait.solved_loads=old
                else:
                    solved=gait.solved_loads
                restore_loads=gait.solved_loads
                gait.solved_loads=solved
                sample=gait.sample()
                gait.solved_loads=restore_loads
                stance.append(np.r_[float(gait.in_stand(sample)),sample.q.ravel(),sample.dq.ravel(),sample.feet.ravel()])
                measured=ab.array(robot.get_dofs_position(dofs_idx_local=arms)).copy()
            mover.reapply_last_kinematic_pose()
            end=perf_counter()
            if k<0:
                continue
            rows.append(np.r_[k,ab.array(robot.get_pos()),ab.array(robot.get_quat()),ab.array(robot.get_vel()),
                              ab.array(robot.get_ang()),solved[0],u,seq,audit.writes,
                              int(c._faulted),int(getattr(c,"_walking_recovery",False)),
                              int(getattr(c,"_stand_recovery",False)),np.array([a-t,b-a,d-b,end-d,end-t])*1000])
            history.append([request or "",segment or "",gait.phase,gait.mode or "",gait.reason,
                            "mpc" if audit.owner==1 else "home",audit.kind,",".join(calls),
                            str(mpc.locomotion_stage),str(c.fault_reason or "")])
            outputs.append(audit.output.copy())
            measurements.append(np.r_[target,measured])
            if k%250==0:
                print("TICK",k,history[-1],flush=True)
        np.savez_compressed(out/(case["name"]+".npz"),rows=rows,history=history,output=outputs,
                            arm=measurements,stance=stance,stop_ticks=stop_ticks,case=json.dumps(case),solver=json.dumps(audit.counts))
