"""Isolated moving-arm metrology with a fixed leg servo and no external forces."""
import json
import numpy as np
if __package__:
    from .go2_gen2_physics import trajectory
else:
    from go2_gen2_physics import trajectory


def schedule(case):
    paths=[trajectory(r) for r in case["moving_probes"]]
    home=paths[0][0]
    if not all(np.array_equal(q[0],home) and np.array_equal(q[-1],home) for q in paths):
        raise ValueError("inconsistent rest pose")
    hold=np.tile(home,(case["tail"],1))
    xyz=[np.tile(home,(case["settle"],1))]
    spans=[]
    for path in paths:
        start=sum(map(len,xyz))
        spans.append([start,start+len(path)//2,start+len(path)])
        xyz.extend((path,hold))
    q=np.concatenate(xyz)
    u=np.c_[q[:,:2],np.repeat(q[:,2:],5,axis=1),np.zeros((len(q),2))]
    dq=np.diff(u,axis=0,prepend=u[:1])/.01
    ddq=np.diff(dq,axis=0,prepend=dq[:1])/.01
    return q,dq,ddq,np.array(spans)


def passive_effort(mode, velocity, damping, frictionloss):
    """Internal actuator feedforward. Static joints get no friction bias."""
    if mode not in ("viscous","friction","carriage","proximal"):
        raise ValueError("unknown passive compensation")
    result=damping*velocity
    if mode=="friction":
        result=result+frictionloss*np.sign(velocity)
    elif mode in ("carriage","proximal"):
        if velocity.shape[-1]!=14:
            raise ValueError("expected the full ordered arm")
        stop=2 if mode=="carriage" else 7
        result[..., :stop]+=frictionloss[:stop]*np.sign(velocity[..., :stop])
    return result


def acquire(ab,cfg,case,out,resources,info):
    from elesim_sim.runtime import SimMover
    from go2_compound_boot import FEET, _forces, set_foot_friction, read_foot_friction
    from go2_gen2_support import StaticSupport
    from go2_gen2_inverse import InverseArm
    scene,robot,legs,names,arms,servo,initial=resources
    if (names[:12]!=["j_plate_housing","j_housing_wedge","j_wedge_node0"]+
            [f"j_node{i}_node{i+1}" for i in range(9)] or len(arms)!=14):
        raise ValueError("joint order")
    q,dq,ddq,spans=schedule(case)
    gravity=StaticSupport(case["robot_xml"],info)
    inverse=InverseArm(case["robot_xml"],info)
    if "friction" in case["modes"]:
        for field in ("damping","frictionloss","armature"):
            read=getattr(robot,"get_dofs_"+field)
            values=ab.array(read(dofs_idx_local=arms)).reshape(14).astype(float)
            if not np.all(np.isfinite(values)&(values>=0)):
                raise ValueError("nonphysical passive coefficients")
            info[field]=values
            print("ARM_COEFFICIENT",field,values.tolist(),flush=True)
    feet=[robot.get_link(name) for name in FEET]
    if scene.sim.substeps!=4 or not np.isclose(scene.sim.substep_dt,.0025):
        raise ValueError("physics rate")
    obs={k:[] for k in ("poses","quats","rest","arm","rates","efforts","servo_effort",
                        "moving","twist","pre_pose","pre_quat","bad_contact")}
    hand={l.idx for l in robot.links if l.name in info["links"][info["links"].index("plate"):]}
    for mode in case["modes"]:
        ab.reset_case(*resources,q[0])
        set_foot_friction(robot,.8)
        mover=SimMover(robot,cfg.sim_param,cfg.joint_limit,10,5,linear_joint_name=names[0],
                       roll_joint_name=names[1],bend_joint_names=names[2:12],control_mode="ideal",
                       mapping_cfg=cfg.mapping_config)
        mover.set_4dof_instant(*q[0])
        for k,target in enumerate(q):
            P=ab.array(robot.get_links_pos()).reshape(-1,3).copy()
            Q=ab.array(robot.get_links_quat()).reshape(-1,4).copy()
            obs["pre_pose"].append(P)
            obs["pre_quat"].append(Q)
            if mode=="restore":
                effort=np.zeros(14)
            elif mode=="gravity":
                effort=gravity.effort(P,Q)
            elif mode in ("inverse","viscous","friction","carriage","proximal"):
                # Isolate internal inertia of the commanded motion. This
                # reference assumes a stationary plate. The base is free.
                effort,_=inverse.solve(P,Q,dq[k],ddq[k],root_omega=np.zeros(3),
                                       root_alpha=np.zeros(3),root_acc=np.zeros(3))
                if mode!="inverse":
                    effort+=passive_effort(mode,dq[k],info["damping"],info["frictionloss"])
                    if not np.all(np.abs(effort)<=inverse.bounds):
                        raise ValueError("arm effort bound")
            else:
                raise ValueError("mode")
            if dq[k].any():
                mover.control_4dof(*target,timed_velocity=dq[k,[0,1,2,7]])
            else:
                mover.set_4dof_instant(*target)
            moving=mover._ideal_step_start is not None
            if moving!=bool(dq[k].any()) or mover._stationary_hold:
                raise ValueError("unexpected mover state")
            robot.control_dofs_force(effort,dofs_idx_local=arms)
            servo.step()
            if moving:
                mover.step_moving_ideal_arm(scene,{})
            else:
                scene.step()
            if mover._ideal_step_start is not None:
                raise ValueError("incomplete arm step")
            obs["moving"].append(moving)
            obs["efforts"].append(effort.copy())
            obs["rest"].append(_forces(robot,ab.trial_floor,feet))
            obs["poses"].append(ab.array(robot.get_links_pos()).reshape(-1,3).copy())
            obs["quats"].append(ab.array(robot.get_links_quat()).reshape(-1,4).copy())
            obs["twist"].append(np.r_[ab.array(robot.get_vel()),ab.array(robot.get_ang())])
            for key,fn in (("arm",robot.get_dofs_position),("rates",robot.get_dofs_velocity),
                           ("servo_effort",robot.get_dofs_control_force)):
                obs[key].append(ab.array(fn(dofs_idx_local=arms)).copy())
            contact=robot.get_contacts(is_padded=True)
            valid=contact["valid_mask"]
            obs["bad_contact"].append(any(hand.intersection(ab.array(contact[f][valid]).tolist())
                                          for f in ("link_a","link_b")))
            mover.reapply_last_kinematic_pose()
        read_foot_friction(robot,.8)
        print("MOVING",mode,len(q),np.mean(np.array(obs["rest"][-100:])[:,:,2].sum(1)),flush=True)
    obs={k:np.asarray(v).reshape(3,len(q),*np.shape(v[0])) for k,v in obs.items()}
    np.savez_compressed(out/(case["name"]+".npz"),**info,**obs,case=json.dumps(case),
                        attempts=servo.attempts,q=q,dq=dq,ddq=ddq,spans=spans)
