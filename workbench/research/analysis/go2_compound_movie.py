"""Synchronous 25 fps visual replay of three 100 Hz compound trials.

Use the actual poses recorded at ticks 0,4,8,... . No interpolation, inferred
trajectory or renderer calls into the simulated controller. A failed panel
freezes at its last sampled pose while other panels keep running.
"""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import go2_loop_mesh_video as mesh
    from .go2_compound_score import velocity, score
else:
    import go2_loop_mesh_video as mesh
    from go2_compound_score import velocity, score

MODEL = Path(__file__).resolve().parents[3]/'payload/data/models/assemblies/zed-mini'
PHYSICS_HASH = 'a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157'
W, H, TOP, HEIGHT = 640, 380, 84, 544
FPS = 25
INK, LIGHT, DIM = (37,29,23), (247,245,237), (207,193,175)
COLORS = ((250,187,104),(68,182,245),(167,225,96))
DANGER = (95,107,255)


def model_links(model):
    physics = model/'robot.physics.urdf'
    if sha256(physics.read_bytes()).hexdigest()!=PHYSICS_HASH:
        raise ValueError(f'Unrecognized physics model {physics}')
    names = [link.get('name') for link in ET.parse(physics).findall('link')]
    visual = [link.get('name') for link in ET.parse(model/'robot.urdf').findall('link')]
    if sorted(names)!=sorted(visual) or len(names)!=len(set(names)):
        raise ValueError('Physics and visual assemblies differ')
    return names


@dataclass
class Trial:
    path: Path
    case: dict
    rows: np.ndarray
    poses: np.ndarray
    rotations: np.ndarray
    fault: str
    release: int
    speed: np.ndarray
    summary: dict

    @classmethod
    def read(cls,path,names):
        with np.load(path,allow_pickle=False) as f:
            case,rows = json.loads(str(f['case'])),f['rows']
            links,xyz,quat = list(f['links']),f['pos'],f['quat']
            fault = str(f['fault'])
        k = len(rows)-1
        n = case.get('n',350)
        if (k<0 or rows.shape!=(k+1,59) or not np.array_equal(rows[:,0],np.arange(k+1))
                or not np.isfinite(rows).all() or rows[n:,56:59].any()):
            raise ValueError(f'{path}: invalid 100 Hz telemetry')
        if sorted(links)!=sorted(names):
            raise ValueError(f'{path}: link mismatch')
        count = k//4+1
        if (xyz.shape!=(count,len(names),3) or quat.shape!=(count,len(names),4)
                or not np.isfinite(xyz).all() or not np.isfinite(quat).all()
                or not np.allclose(np.linalg.norm(quat,axis=2),1,rtol=0,atol=1e-4)):
            raise ValueError(f'{path}: missing or invalid 25 Hz poses; requires film=True')
        order = [links.index(name) for name in names]
        poses = xyz[:,order]
        rot = Rotation.from_quat(quat[:,order][...,[1,2,3,0]].reshape(-1,4))
        matrices = rot.as_matrix().reshape(count,len(names),3,3)
        ref = rows[::4]
        base = names.index('base')
        pos_err = float(abs(poses[:,base]-ref[:,1:4]).max())
        expected = Rotation.from_euler('xyz',ref[:,4:7],degrees=True).as_matrix()
        rot_err = float(abs(matrices[:,base]-expected).max())
        if max(pos_err,rot_err)>1e-5:
            raise ValueError(f'{path}: base pose time mismatch')
        if not fault and k!=n+case.get('tail',220):
            fault = 'incomplete recording'
        speeds = velocity(rows)
        result = score(path) if k>=2 else {}
        summary = dict(file=path.name,case=case['name'],path=case['path'],key=case['key'],
                       frames=count,links=len(names),pos_err_m=pos_err,rot_matrix_err=rot_err,
                       release_s=n/100,release_reached=k>=n,end_s=k/100,last_pose_s=(count-1)/FPS,
                       fault=fault,home=bool(result.get('home',False)),stand=bool(result.get('stand',False)),
                       roll_max_deg=abs(rows[:,4]).max(),pitch_max_deg=abs(rows[:,5]).max())
        constant = k>=350 and n>=350 and np.all(rows[:350,56:59]==rows[0,56:59])
        for i,axis in enumerate('xyw'):
            target = rows[0,56+i]
            ratio = None
            if constant and target:
                ratio = 100*speeds[150:350,i].mean()/target
                np.testing.assert_allclose(result['r'+axis],ratio,atol=1e-8,rtol=0)
            summary['r'+axis+'_pct'] = ratio
        return cls(path,case,rows,poses,matrices,fault,n,speeds,summary)

    @property
    def frames(self):
        # The first frame at or after a fault can lie beyond the last recorded pose.
        return max(len(self.poses),(len(self.rows)+2)//4+1 if self.fault else 0)


def label(im,text,x,y,color=LIGHT,size=.58,weight=1):
    cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_DUPLEX,size,color,weight,cv2.LINE_AA)


def panel(gl,objects,trial,idx,frame,total):
    k = frame*4
    end = len(trial.rows)-1
    j = min(k,end)
    p = min(frame,len(trial.poses)-1)
    row = trial.rows[j]
    card = np.full((HEIGHT,W,3),INK,np.uint8)
    color = COLORS[idx]
    name = trial.case['path']
    title = {'A':'MPPI','B':'CTS','C':'CTS + BRAKE','D0':'FIXED CORRECTION',
             'D1':'LEARNED RESIDUAL'}.get(name,'CANDIDATE')
    if name=='D2':
        title = 'CTS + PPO + BRAKE' if trial.case.get('correction') else 'CTS + LOAD BRAKE'
    if name=='diagnostic':
        cfg=trial.case.get('correction')
        if cfg:
            name='PPO'
            title='TEACHER' if 'guided' in trial.case['diagnostic'] else 'NO TEACHER'
            title+=f" / {cfg['seed']}"
        else:
            name,title='FIX','CTS + LOAD BRAKE'
    if trial.case.get('group')=='restart':
        opt=trial.case['event_stop']
        name='FWD'
        title=('UNLOAD VERIFIED' if opt.get('verify_departure') else
               'FIRST UNLOAD' if opt.get('swing_window') else 'DIRECT BRAKE')
    label(card,name,18,34,color,.78,2)
    label(card,title,76,33,LIGHT,.64)
    key=trial.case['key']
    if len(key)==2 and key[0] in 'WSAD' and key[1] in 'QE':
        move=dict(W='FWD',S='BACK',A='LEFT',D='RIGHT')[key[0]]
        turn='CCW' if key[1]=='Q' else 'CW'
        label(card,f'{key}   {move} + {turn}',320,33,DIM,.51)
    label(card,f'{j/100:5.2f} s',530,33,LIGHT,.68)
    u = row[56:59]
    if j<trial.release:
        status = 'MOVE' if u.any() else 'ZERO'
        label(card,f'vx {u[0]:+.2f}    vy {u[1]:+.2f}    wz {u[2]:+.2f}',18,67,DIM,.55)
    else:
        status = 'BRAKE'
        label(card,f'RELEASED AT {trial.release/100:.2f} s    /    ZERO COMMAND',18,67,DIM,.54)
        if j>=trial.release+50 and trial.rows[j-49:j+1,9].all():
            status = 'STAND'
        if j>=trial.release+100 and trial.rows[j-99:j+1,9].all():
            status = 'HOLD' if trial.case.get('pose')=='capture' else 'HOME'
    failed = bool(trial.fault and k>=end)
    if failed or k>end:
        status = 'FAULT' if failed else 'END'
    label(card,status,534,67,DANGER if failed else color,.59)
    image = mesh.render(gl,objects,trial.poses[p],trial.rotations[p],trial.rows[4*p,1:4])
    card[TOP:TOP+H] = image
    if failed or k>end:
        cv2.rectangle(card,(0,TOP+H-47),(W,TOP+H),INK,-1)
        reason=trial.fault.replace('GPU MPC produced no finite force trajectory','No finite MPPI force trajectory')
        msg = f'END {end/100:.2f} s  /  {reason or "recording complete"}'
        label(card,msg,18,TOP+H-16,DANGER if failed else DIM,.57)
    speed = trial.speed[max(0,j-10):j].mean(0) if j else np.zeros(3)
    label(card,'BODY',18,493,color,.53)
    label(card,f'x {speed[0]:+.2f}   y {speed[1]:+.2f} m/s    yaw {speed[2]:+.2f} rad/s',100,493,LIGHT,.55)
    label(card,f'Roll {row[4]:+.1f} deg     Pitch {row[5]:+.1f} deg',18,526,DIM,.54)
    label(card,f'Release {trial.release/100:.2f} s',461,526,DIM,.52)
    card[TOP-6:TOP,:] = (88,74,63)
    x = min(W,round(W*k/total))
    card[TOP-6:TOP,:x] = DANGER if failed else color
    marker = round(W*trial.release/total)
    if marker<=W:
        card[TOP-9:TOP,max(0,marker-2):marker+2] = LIGHT
    card[:,:2] = card[:,-2:] = INK
    return card


def render(paths,out,model=MODEL):
    names = model_links(model)
    trials = [Trial.read(p,names) for p in paths]
    paths = [t.case['path'] for t in trials]
    additional=(paths[0]=='D0' and set(paths[1:])=={'D2','diagnostic'}
                and all(t.case.get('split')=='blind' for t in trials))
    release=(paths==['D2']*3 and all(t.case.get('group')=='restart' for t in trials)
             and len({t.case['mu'] for t in trials})==1 and len({t.case['seed'] for t in trials})==1)
    if (len(trials)!=3 or (paths[:2]!=['A','B'] and paths!=['A','D0','D2'] and not additional and not release)
            or len({t.case['key'] for t in trials})!=1):
        raise ValueError('Expected matched MPPI, reference and candidate on the same key')
    for other in trials[1:]:
        if trials[0].case.get('condition')!=other.case.get('condition'):
            raise ValueError('Mismatched registered condition')
        if trials[0].release != other.release:
            raise ValueError('Mismatched release')
        np.testing.assert_array_equal(trials[0].rows[0,1:56],other.rows[0,1:56],
                                      err_msg='Different measured initial pose')
        common = min(trials[0].release,other.release,len(trials[0].rows),len(other.rows))
        np.testing.assert_allclose(trials[0].rows[:common,56:59],other.rows[:common,56:59],
                                   rtol=0,atol=1e-8,err_msg='Mismatched external commands')
    mesh.W,mesh.H = W,H
    gl = mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(mesh.ct.c_float(.86),mesh.ct.c_float(.86),mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects = mesh.geometry(gl,model/'robot.urdf',names)
    objects = [(i,b,m,(.53,.56,.59) if names[i].startswith(('plate','housing','wedge','node')) else c)
               for i,b,m,c in objects]
    count = max(t.frames for t in trials)
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp = out.with_suffix('.partial.mp4')
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{3*W}x{HEIGHT}',
           '-r',str(FPS),'-i','-','-an','-vcodec','libx264','-preset','veryfast','-crf','17',
           '-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for k in range(count):
            panels = [panel(gl,objects,t,i,k,max(1,(count-1)*4)) for i,t in enumerate(trials)]
            enc.stdin.write(np.hstack(panels).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('ffmpeg failed')
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                                     '-show_entries','stream=width,height,r_frame_rate,nb_read_frames',
                                     '-of','json',str(tmp)])
    stream = json.loads(probe)['streams'][0]
    if (stream['r_frame_rate']!='25/1' or int(stream['nb_read_frames'])!=count
            or stream['width']!=3*W or stream['height']!=HEIGHT):
        raise ValueError(stream)
    tmp.replace(out)
    with out.with_suffix('.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=trials[0].summary.keys())
        writer.writeheader()
        writer.writerows(t.summary for t in trials)
    print(out,stream,'seconds',count/FPS,'visual meshes',len(objects))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',type=Path,nargs=3,metavar='NPZ')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=MODEL)
    args = parser.parse_args()
    render(args.paths,args.out,args.model)
