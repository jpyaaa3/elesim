"""Genesis rigid-body contact test of the B profile. Run from EleSim root."""
from pathlib import Path
import json
import argparse
import numpy as np
import genesis as gs

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/'workbench/evidence/generated/arm-exploration'
MODEL = ROOT/'payload/data/models/assemblies/zed-mini/arm.physics.urdf'
DT = .004
WALL = .550104  # closed claw mesh starts at x=515.104 mm


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",action="store_true")
    video=parser.parse_args().video
    OUT.mkdir(parents=True, exist_ok=True)
    gs.init(backend=gs.cpu, logging_level='warning', seed=0)
    scene = gs.Scene(show_viewer=False,vis_options=gs.options.VisOptions(ambient_light=(.62,.62,.62)),sim_options=gs.options.SimOptions(dt=DT,substeps=8),
        rigid_options=gs.options.RigidOptions(enable_self_collision=False,max_collision_pairs=128))
    arm = scene.add_entity(gs.morphs.URDF(file=str(MODEL),fixed=True,merge_fixed_links=False,
                           default_armature=.01,decompose_robot_error_threshold=.15),
                           material=gs.materials.Rigid(friction=.04))
    wall = scene.add_entity(gs.morphs.Box(pos=(WALL+.025,0,.1),size=(.05,1.,.6),fixed=True),
                            surface=gs.surfaces.Default(color=(.12,.39,.72)),
                            material=gs.materials.Rigid(friction=.04))
    if video:
        camera=scene.add_camera(res=(1280,720),pos=(.115,-.14,1.12),
                                lookat=(.115,.088,.089),fov=33,near=.03,far=5.,GUI=False)
    print('building' ,flush=True)
    scene.build()
    print('built', [(l.name,l.idx) for l in arm.links],flush=True)
    print([j.name for j in arm.joints],flush=True)
    print('contact keys',arm.get_contacts(is_padded=True).keys(),flush=True)
    if video:
        camera.start_recording(save_to_filename=str(OUT/'genesis-b-contact.mp4'),fps=25)
        run(scene,arm,wall,True,video=True)
        camera.stop_recording()
        return
    run(scene,arm,wall,True)
    scene.reset()
    run(scene,arm,wall,False)


def run(scene,arm,wall,profile_b,video=False):
    names=[l.name for l in arm.links]
    links={l.idx:l.name for l in arm.links}
    order=['housing','wedge']+['node'+str(i) for i in range(10)]+['gripper_claw_left','gripper_claw_right']
    ids=[next(j.dofs_idx_local[0] for j in arm.joints if j.name.endswith("_"+name.replace("gripper_claw","claw"))) for name in order]
    print('indices',ids,flush=True)
    kp=[45000,500]
    kd=[480,10]
    limit=[100,12]
    pd=[(400,360),(100,90)] if profile_b else [(240,260),(180,150)]
    for (p,d),k in zip(pd,[10.6/4.4,7.3/4.4]):
        # Same assumed current conversion as xm540.js. Five equal joints in series.
        kp.extend([5*k*.00269*p/128*4096/(2*np.pi)]*5)
        kd.extend([5*k*.00269*d/16/(.229*2*np.pi/60)]*5)
        limit.extend([k*1486*.00269]*5)
    kp.extend([10000]*2);kd.extend([25]*2);limit.extend([20]*2)
    arm.set_dofs_kp(np.array(kp),dofs_idx_local=ids)
    arm.set_dofs_kv(np.array(kd),dofs_idx_local=ids)
    arm.set_dofs_force_range(-np.array(limit),np.array(limit),dofs_idx_local=ids)
    cmd=np.array([-.115,np.pi/2]+[0.]*5+[np.deg2rad(4.)]*5+[0.,0.])
    arm.set_dofs_position(cmd,dofs_idx_local=ids)
    frames=[]
    effort=[]
    if not video:
        from genesis.engine.solvers.rigid.rigid_solver import qd_to_torch
        bend_ids=[arm.dof_start+j for j in ids[2:12]]
    def arr(t):
        return t.detach().cpu().numpy()
    for i in range(round(15/DT)):
        t=(i+1)*DT
        z=min(t-1,13.5-t)
        ease=lambda u:.5-.5*np.cos(np.pi*min(1,max(0,u)))
        cmd[0]=-.115+.035*ease(z/1.5)+.06*ease((z-1.5)/4)
        arm.control_dofs_position(cmd,dofs_idx_local=ids)
        scene.step()
        if not video:
            # Last substep's applied control effort, after force clipping.
            applied=qd_to_torch(arm.solver.dyn_state.dofs.qf_applied, transpose=True)
            effort.append([t,*arr(applied).reshape(-1)[bend_ids].tolist()])
        if i%5!=4:continue
        q=arr(arm.get_dofs_position(dofs_idx_local=ids)).reshape(-1)
        contacts=arm.get_contacts(with_entity=wall,is_padded=True)
        valid=arr(contacts['valid_mask']).reshape(-1).astype(bool)
        force=arr(contacts['force_a']).reshape(-1,3)[valid]
        hits=sorted(set(links[int(n)] for key in ('link_a','link_b')
                        for n in arr(contacts[key]).reshape(-1)[valid] if int(n) in links))
        N=float(np.abs(force[:,0]).sum())
        ab=np.rad2deg([q[2:7].sum(),q[7:12].sum()])
        if i%250==249:print(t,q[:2],ab,N,hits,flush=True)
        frames.append(dict(t=t,q=q.tolist(),target=float(cmd[0]),ab=ab.tolist(),N=N,hits=hits,
                           pos=arr(arm.get_links_pos()).reshape(-1,3).tolist(),
                           quat=arr(arm.get_links_quat()).reshape(-1,4).tolist()))
    name='genesis-wall.json' if profile_b else 'genesis-previous.json'
    if video:name='genesis-b-contact.json'
    if effort:
        np.savetxt(OUT/name.replace('.json','-effort.csv'),effort,delimiter=',',
                   header='seconds,'+','.join(f'node{i}_Nm' for i in range(10)),comments='')
    (OUT/name).write_text(json.dumps(dict(names=names,wall=WALL,pd=pd,frames=frames),allow_nan=False))


if __name__=='__main__':
    main()
