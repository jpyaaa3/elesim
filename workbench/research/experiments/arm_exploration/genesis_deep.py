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


def sled_model(geared=False):
    import xml.etree.ElementTree as ET
    tree=ET.parse(MODEL)
    root=tree.getroot()
    for mesh in root.iter('mesh'):
        mesh.set('filename',str(MODEL.parent/mesh.get('filename')))
    root.insert(0,ET.fromstring('<link name="ground"/>'))
    root.append(ET.fromstring("""<joint name="advance" type="prismatic">
    <parent link="ground"/><child link="plate"/><axis xyz="1 0 0"/>
    <limit lower="0" upper=".35" effort="300" velocity=".1"/></joint>"""))
    if geared:
        joints={j.find("child").get("link"):j for j in root.findall("joint")}
        for start in (0,5):
            master=joints[f"node{start}"].get("name")
            for i in range(start+1,start+5):
                ET.SubElement(joints[f"node{i}"],"mimic",joint=master,multiplier="1",offset="0")
    path=OUT/("geared-sled.urdf" if geared else "sled.urdf")
    tree.write(path)
    return path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",action="store_true")
    parser.add_argument("--release", action="store_true", help="Remove wall at 8.30 s and hold advance")
    parser.add_argument("--gravity", action="store_true", help="Roll zero with 5 s initial free hold, then press and release")
    parser.add_argument("--compensation", choices=("off","fixed","tracking"), default="off")
    parser.add_argument("--geared",action="store_true",help="One drive and four mimic constraints per bend")
    args=parser.parse_args()
    if args.compensation != "off":
        args.gravity=True
    video=args.video
    if args.gravity:
        args.release=True
    prefix='genesis-gravity' if args.gravity else ('genesis-release' if args.release else 'genesis-deep')
    if args.compensation != "off":prefix+="-"+args.compensation
    if args.geared:prefix=prefix.replace("genesis-","geared-")
    OUT.mkdir(parents=True, exist_ok=True)
    gs.init(backend=gs.cpu, logging_level='warning', seed=0)
    scene = gs.Scene(show_viewer=False,vis_options=gs.options.VisOptions(ambient_light=(.62,.62,.62)),sim_options=gs.options.SimOptions(dt=DT,substeps=8),
        rigid_options=gs.options.RigidOptions(enable_self_collision=False,max_collision_pairs=128))
    arm = scene.add_entity(gs.morphs.URDF(file=str(sled_model(args.geared)),fixed=True,merge_fixed_links=False,
                           default_armature=.01,decompose_robot_error_threshold=.15),
                           material=gs.materials.Rigid(friction=.04))
    wall = scene.add_entity(gs.morphs.Box(pos=(WALL+.025,0,.1),size=(.05,1.6,1.6 if args.gravity else .6),fixed=True),
                            surface=gs.surfaces.Default(color=(.12,.39,.72)),
                            material=gs.materials.Rigid(friction=.04))
    if video:
        camera=scene.add_camera(res=(1280,720),pos=(.32,-1.32,-.176) if args.gravity else (.29,.154,1.11),
                                lookat=(.32,0,-.176) if args.gravity else (.29,.155,.089),fov=39,near=.03,far=5.,GUI=False)
    if args.geared:
        print("gear constraints",len(arm.equalities))
        assert len(arm.equalities)==8
        for equality in arm.equalities:
            equality.set_sol_params(np.array([.0012,1.,.999,.999,.001,.5,2.]))
    print('building' ,flush=True)
    scene.build()
    print('built', [(l.name,l.idx) for l in arm.links],flush=True)
    print([j.name for j in arm.joints],flush=True)
    print('contact keys',arm.get_contacts(is_padded=True).keys(),flush=True)
    if video:
        camera.start_recording(save_to_filename=str(OUT/(prefix+'.mp4')),fps=25)
        run(scene,arm,wall,True,video=True,release=args.release,gravity=args.gravity,mode=args.compensation,geared=args.geared)
        camera.stop_recording()
        return
    run(scene,arm,wall,True,release=args.release,gravity=args.gravity,mode=args.compensation,geared=args.geared)

def run(scene,arm,wall,profile_b,video=False,release=False,gravity=False,mode="off",geared=False):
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
    ids.append(next(j.dofs_idx_local[0] for j in arm.joints if j.name=="advance"))
    kp.append(60000)
    kd.append(900)
    limit.append(160)
    distributed_kp=kp.copy()
    if geared:
        # Shaft displacement is 5 times master displacement. Virtual work
        # multiplies master effort by 5, hence 25x shaft stiffness and damping.
        for start in (2,7):
            for gains in (kp,kd):
                gains[start:start+5]=[5*gains[start],0.,0.,0.,0.]
            limit[start]*=5
    arm.set_dofs_kp(np.array(kp),dofs_idx_local=ids)
    arm.set_dofs_kv(np.array(kd),dofs_idx_local=ids)
    arm.set_dofs_force_range(-np.array(limit),np.array(limit),dofs_idx_local=ids)
    cmd=np.array([-.115,0. if gravity else np.pi/2]+[0.]*5+[np.deg2rad(4.)]*5+[0.,0.,0.])
    arm.set_dofs_position(cmd,dofs_idx_local=ids)
    initial=arm.get_links_pos().detach().cpu().numpy().reshape(-1,3).tolist()
    frames=[]
    effort=[]
    from genesis.engine.solvers.rigid.rigid_solver import qd_to_torch
    bend_ids=[arm.dof_start+j for j in ids[:12]]
    def arr(t):
        return t.detach().cpu().numpy()
    ticks=np.zeros(2,dtype=int)
    if mode != "off":
        from bend_gravity import GravityOffset, TICK
        feedforward=GravityOffset(MODEL,cmd,distributed_kp)
        delayed=cmd.copy()
    delay=5 if gravity else 0
    for i in range(round((14+delay)/DT)):
        t=(i+1)*DT
        if release and i == round((8.30+delay)/DT):
            wall.set_pos((3.,0.,.1))
        if (mode=="fixed" and i==0) or (mode=="tracking" and i%round(.1/DT)==0):
            ticks=feedforward.ticks(delayed)
            delayed=arr(arm.get_dofs_position(dofs_idx_local=ids)).reshape(-1).copy()
            cmd[2:12]=feedforward.target+np.repeat(ticks*TICK/5,5)
        elapsed=t-delay
        z=(min(elapsed,8.30) if release else elapsed)-.5
        ease=lambda u:.5-.5*np.cos(np.pi*min(1,max(0,u)))
        cmd[0]=-.115+.035*ease(z/1.0)+.08*ease((z-1)/4)
        cmd[-1]=.27*ease((z-4)/8)
        arm.control_dofs_position(cmd,dofs_idx_local=ids)
        scene.step()
        # Last substep's applied control effort, after force clipping.
        applied=qd_to_torch(arm.solver.dyn_state.dofs.qf_applied, transpose=True)
        effort.append([t,*arr(applied).reshape(-1)[bend_ids].tolist()])
        if np.any(np.abs(effort[-1][3:]) >= np.array(limit[2:12])-1e-5):
            print('saturation',t)
            break
        if i%5!=4:continue
        q=arr(arm.get_dofs_position(dofs_idx_local=ids)).reshape(-1)
        contacts=arm.get_contacts(with_entity=wall,is_padded=True)
        valid=arr(contacts['valid_mask']).reshape(-1).astype(bool)
        force=arr(contacts['force_a']).reshape(-1,3)[valid]
        hits=sorted(set(links[int(n)] for key in ('link_a','link_b')
                        for n in arr(contacts[key]).reshape(-1)[valid] if int(n) in links))
        N=float(np.abs(force[:,0]).sum())
        ab=np.rad2deg([q[2:7].sum(),q[7:12].sum()])
        if i%250==249:print(t,ab,N,"spread deg",np.rad2deg(np.ptp(q[2:12].reshape(2,5),axis=1)),flush=True)
        frames.append(dict(t=t,offset_ticks=ticks.tolist(),q=q.tolist(),target=float(cmd[0]),ab=ab.tolist(),N=N,hits=hits,
                           pos=arr(arm.get_links_pos()).reshape(-1,3).tolist(),
                           quat=arr(arm.get_links_quat()).reshape(-1,4).tolist()))
    name='genesis-deep-test.json'
    if video:name='genesis-deep.json'
    if release:name=name.replace('deep','release')
    if gravity:name=name.replace('release','gravity')
    if mode != "off":name=name.replace("gravity","gravity-"+mode)
    if geared:name=name.replace("genesis-","geared-")
    if effort:
        np.savetxt(OUT/name.replace('.json','-effort.csv'),effort,delimiter=',',
                   header='seconds,linear_N,roll_Nm,'+','.join(f'node{i}_Nm' for i in range(10)),comments='')
    (OUT/name).write_text(json.dumps(dict(names=names,initial=initial,wall=WALL,pd=pd,frames=frames),allow_nan=False))


if __name__=='__main__':
    main()
