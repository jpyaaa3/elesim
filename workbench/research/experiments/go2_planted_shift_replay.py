"""Film the common-Stand Home pair or replay the earlier closed-loop controls."""
import argparse
import csv
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from go2_cts_rollout import Plant, collect
from go2_cts_planted_ppo import MOTION_TICKS, HOLD_TICKS, WARMUP_TICKS
import go2_loop_mesh_video as mesh


class RecordedPlant(Plant):
    def state(self):
        if self.elapsed>=0 and self.record:
            self.xyz.append(self.robot.get_links_pos().cpu().numpy()[:2].copy())
            self.quats.append(self.robot.get_links_quat().cpu().numpy()[:2].copy())
        self.elapsed+=1
        return super().state()


def metrics(data,heading):
    state=data['state']
    target=data['target']-state[0,:,:2]
    axis=target/np.linalg.norm(target,axis=1)[:,None]
    moved=1000*np.einsum('tij,ij->ti',state[:,:,:2]-state[0,:,:2],axis)
    slip=1000*np.linalg.norm(data['feet']-data['anchor'][None],axis=-1)
    rows=[]
    for i in range(4):
        peaks=slip[:,i].max(0)
        rows.append(dict(heading_rad=heading,pose='Home' if i<2 else 'Capture',
                         command_mm=1000*sum(data['cases'][i,1:]),
                         final_along_mm=moved[-1,i],max_along_mm=moved[:,i].max(),
                         endpoint_error_mm=1000*np.linalg.norm(state[-1,i,:2]-data['target'][i]),
                         max_foot_mm=peaks.max(),**dict(zip(('FL_mm','FR_mm','RL_mm','RR_mm'),peaks)),
                         lost_ticks=int((data['loads'][:,i]<=1).any(1).sum()),
                         min_load_N=data['loads'][:,i].min()))
    return rows,moved,slip


def render(path,urdf,encoder,plant,data,moved,slip,labels):
    mesh.W,mesh.H=600,400
    gl=mesh.gl_context()
    geom=mesh.geometry(gl,urdf,[l.name for l in plant.robot.links])
    xyz=np.array(plant.xyz);quats=np.array(plant.quats)
    rot=Rotation.from_quat(quats[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*quats.shape[:-1],3,3)
    assert len(xyz)==len(moved)==451
    with subprocess.Popen([encoder,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1200x480',
                           '-r','50','-i','-','-c:v','libx264','-threads','3','-pix_fmt','yuv420p',
                           '-movflags','+faststart',str(path)],stdin=subprocess.PIPE) as proc:
        for k in range(len(xyz)):
            panels=[]
            for i,name in enumerate(labels):
                panel=np.full((480,600,3),245,np.uint8)
                panel[:400]=mesh.render(gl,geom,xyz[k,i],rot[k,i],data['state'][0,i,:3])
                mesh.label(panel,f'{name}     {k*.02:.2f} s',(12,32),.7)
                peak=slip[:2*k,i].max() if k else 0
                mesh.label(panel,f'Body along command: {moved[k,i]:.2f} mm',(12,431),.63)
                mesh.label(panel,f'Peak foot shift: {peak:.2f} mm',(12,462),.63)
                panels.append(panel)
            proc.stdin.write(np.hstack(panels).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('video encoding failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('actor','out','urdf'):p.add_argument(field,type=Path)
    p.add_argument('--encoder',required=True)
    p.add_argument('--fore-aft',action='store_true',help='Render the established +10/-25 mm fore-aft pair')
    p.add_argument('--legacy-lateral',action='store_true',help='Replay the earlier free-settled CTS comparison')
    a=p.parse_args()
    cases=[(3,.010,0.),(3,-.025,0.)] if a.fore_aft else [(3,0.,.025),(3,0.,-.025)]
    labels=('Forward   +10 mm','Backward   -25 mm') if a.fore_aft else ('Left   +25 mm','Mirrored right   -25 mm')
    torch.set_num_threads(1)
    policy=torch.jit.load(str(a.actor),map_location='cpu').eval()
    assert policy.issued_lateral
    if not a.fore_aft and not a.legacy_lateral:
        from go2_planted_common_stand import replay, HOME_SHIFT_SCALE
        replay(policy,a.out,a.urdf,a.encoder,HOME_SHIFT_SCALE)
        raise SystemExit
    a.out.mkdir(parents=True,exist_ok=True)
    plant=RecordedPlant(2,physics_seed=83)
    rows=[]
    for angle in ((.05,) if a.fore_aft else (.05,-.05)):
        plant.set_heading(angle)
        plant.elapsed=-WARMUP_TICKS;plant.record=angle>0;plant.xyz=[];plant.quats=[]
        with torch.no_grad():
            data,_=collect(plant,SimpleNamespace(actor=policy),cases,
                           MOTION_TICKS,HOLD_TICKS,WARMUP_TICKS,evaluation=True,
                           planted_context=True,support_feedback=True,joint_anchor=True)
        assert data['loads'].shape==(900,4,4)
        measurements,moved,slip=metrics(data,angle);rows.extend(measurements)
        np.savez_compressed(a.out/('plus.npz' if angle>0 else 'minus.npz'),**data)
        if plant.record:render(a.out/'home-realtime.mp4',a.urdf,a.encoder,plant,data,moved,slip,labels)
    with (a.out/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
