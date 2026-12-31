"""Recheck fixed-D2 delay pairs and render source-linked 25 fps comparisons."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from . import go2_compound_movie as movie
from .go2_compound_audit import fingerprint, verify_registry
from .go2_compound_score import commanded
from .go2_compound_transitions import contact, write_table
from .go2_delay_pairs import body_force, first_change, verify
from .go2_lateral_support import physical
from ..experiments.go2_delay_pairs import opposite


EXAMPLES = {'representative':'N-random-X2-DE','worst':'N-random-H3-WE'}


def delay_only(frozen, extra):
    """Every field must agree except the mandatory archive ID and one tick of delay."""
    if (frozen.get('boot') is not True or extra != opposite(frozen)
            or type(extra.get('delay')) is not int):
        raise ValueError('Not the exact opposite-delay registration')


def sensor_error(rows, sensed, noise, case):
    expected = np.c_[rows[:,1:4],np.deg2rad(rows[:,4:7]),rows[:,10:56]]
    if sensed.shape!=expected.shape or not np.isfinite(sensed).all():
        raise ValueError('Invalid delivered telemetry')
    if not np.array_equal(noise,np.random.default_rng(case['noise_seed']).normal(
            0.,case['gyro_sigma'],(len(rows),3))):
        raise ValueError('Incorrect output-tick noise')
    source = np.maximum(0,np.arange(len(rows))-case['delay'])
    delivered = expected[source].copy()
    delivered[:,13:16] += noise
    error = float(abs(delivered-sensed).max())
    if not np.isfinite(error) or error>1.e-7:
        raise ValueError('Sensor samples do not realize requested delay')
    return error


def delay_match(a,b):
    """Recheck starts, all fixed hardware, commands, arm, noise and real force requests."""
    c,d = (json.loads(str(z['case'])) for z in (a,b))
    delay_only(c,d)
    keys = ['arm0','arm_dq0','arm_joint_names','stand','history0','links','boot','prep',
            'boundary','mu','domain_mass','domain_live_links','servo_gain','domain_gyro_noise',
            'arm_target']
    if c['pose']=='capture':
        keys.extend('capture_'+k for k in ('body','rpy','joints','feet','loads'))
    for k in keys:
        if not np.array_equal(a[k],b[k]):
            raise ValueError('Mismatched fixed input '+k)
    r,s = a['rows'],b['rows']
    if (not np.array_equal(r[0],s[0]) or not np.array_equal(r[:,56:59],s[:,56:59])
            or not np.array_equal(r[:,0],s[:,0]) or len(r)!=c['n']+221):
        raise ValueError('Unexpected start, request or duration')
    f,g = body_force(r,a['domain_force']),body_force(s,b['domain_force'])
    if f.shape!=g.shape or not np.allclose(f,g,rtol=0.,atol=1.e-6):
        raise ValueError('Different body-frame impulse')
    if c['push']:
        direction = 1 if 'Q' in c['key'] else -1
        body_y = direction*c['push']*float(a['domain_mass'])
        if len(f)!=10 or not np.allclose(f,[0.,body_y,0.],rtol=0.,atol=1.e-6):
            raise ValueError('Wrong applied body-frame wrench')
    elif len(f):
        raise ValueError('Unrequested body-frame force')
    out = dict(force_error_n=float(abs(f-g).max(initial=0.)))
    for z,case in ((a,c),(b,d)):
        out['sensor_error_'+str(case['delay']*10)] = sensor_error(
            z['rows'],z['domain_sensed'],z['domain_gyro_noise'],case)
    x = first_change(a['domain_sensed'],b['domain_sensed'])
    y = first_change(a['write'][:,7:],b['write'][:,7:])
    w = first_change(r[:,1:56],s[:,1:56])
    if None in (x,y,w) or not 2<=x<=y<w:
        raise ValueError('Unexplained divergence before delayed observation')
    return dict(out, first_sensor=x,first_write=y,first_state=w)


def direct_scores(r,n):
    """Recompute the travel and heading windows from changes in measured pose."""
    yaw = np.unwrap(np.deg2rad(r[150:351,6]))
    mid = (yaw[:-1]+yaw[1:])*.5
    horizontal = (r[150:351,1]+1j*r[150:351,2])
    travel = (np.diff(horizontal)*np.exp(-1j*mid)).sum()/2.
    speed = travel.real/r[0,56] if r[0,56] else travel.imag/r[0,57]
    turn = (yaw[-1]-yaw[0])/(2.*r[0,58])
    ready = r[n+1:,9].astype(bool)
    revoked = np.flatnonzero(np.maximum.accumulate(ready)&~ready)+1
    tail = int(np.cumprod(ready[::-1]).sum())
    first_stand = np.flatnonzero(ready)+1
    failures = []
    if abs(speed-1.)>.1+1.e-10:
        failures.append((350,'rx' if r[0,56] else 'ry'))
    if abs(turn-1.)>.1+1.e-10:
        failures.append((350,'rw'))
    if tail < 100:
        failures.append((n+121,'home100'))
    if len(revoked):
        failures.append((n+int(revoked[0]),'stand_revoked'))
    tick,cause = min(failures,default=(None,''))
    return dict(speed_pct=float(100*speed), yaw_pct=float(100*turn),
                tilt_deg=float(abs(r[:,4:6]).max()), tail_ticks=tail,
                first_tick=tick,first_cause=cause,passed=not failures,
                stand=not len(revoked) and tail>=50,home=tail>=100,
                first_stand=int(first_stand[0]) if len(first_stand) else None,
                revoked_ticks=len(revoked),revoked_at=int(revoked[0]) if len(revoked) else None)


def details(z,ref):
    c = json.loads(str(z['case']))
    n,r = c['n'],z['rows']
    if (str(z['fault']) or len(r)!=n+221 or abs(r[:,4:6]).max()>10 or np.any(r[:,7:9])
            or not r[0,9] or not bool(z['boot']) or z['attempts'].size or z['boundary'].any()
            or z['prep'].any() or not np.all(z['source']==[2,0,-1,-1,-1,0,0])
            or not np.all(z['write'][:,0]==1) or z['write'][:,2:7].any()
            or not bool(z['arm_tracking_ok']) or not np.array_equal(r[:,56:59],commanded(c,n+220))
            or not np.allclose(z['mu'],.8*c['mu'],rtol=1.e-6)
            or not np.allclose(z['servo_gain'][2:],z['servo_gain'][:2]*c['gain'],rtol=1.e-6)):
        raise ValueError('Expected complete standing start and independent D2 control')
    if c['pose']=='capture':
        ref = {k:z['capture_'+k] for k in ('body','feet','joints','rpy')}
    flags,metrics = physical(r[n:],ref)
    out = direct_scores(r,n)
    stages = z['stages'][n:]
    changes = [(i,s) for i,s in enumerate(stages) if not i or stages[i-1]!=s]
    lifts = [(i,s[6:]) for i,s in changes if s.startswith('place_')]
    enter = int(z['entry'])-n
    sensed = z['domain_sensed'][n:]
    first_lift = lifts[0][0]
    out.update(name=c['name'],condition=c['condition'],n=n,delay_ms=10*c['delay'],
               order=' '.join(leg for _,leg in lifts),entry=enter,
               lift_times=' '.join(str(t) for t,_ in lifts),
               hold=next((i for i,s in changes if s=='hold'),None),
               release_support=contact(r[n,10:14]),
               lift_support=contact(r[n+first_lift,10:14]),
               sensed_lift_support=contact(sensed[first_lift,6:10]),
               transfer_holds=int(z['held_transfers']),
               peak_cm=float(100*np.linalg.norm(r[n:,1:3]-r[n,1:3],axis=1).max()))
    for i,leg in enumerate(('FL','FR','RL','RR')):
        out[leg+'_sensed_n']=sensed[first_lift,6+i]
        out[leg+'_actual_n']=r[n+first_lift,10+i]
    for t,label in [(121,'deadline'),(out['revoked_at'],'revoked')]:
        if t is None:
            continue
        out[label+'_causes']=' '.join(k for k,v in flags.items() if v[t])
        for k in ('speed_mm_s','omega_rad_s','max_xy_mm','worst_foot'):
            out[label+'_'+k] = metrics[k][t]
    if out['first_stand'] is not None:
        out['peak_omega_after_stand']=max(metrics['omega_rad_s'][out['first_stand']:])
    return out


def confirm(record,result):
    for k in ('passed','first_tick','first_cause','tail_ticks','home','stand'):
        if record[k] != ('' if result[k] is None else str(result[k])):
            raise ValueError('Unexpected '+record['name']+' '+k)
    for k in ('speed_pct','yaw_pct'):
        if abs(float(record[k])-result[k])>1.e-8:
            raise ValueError('Unexpected ratio '+record['name'])


def audit(root):
    freeze,queue = verify_registry(root)
    parent,plans = verify(root,freeze)
    directory = root/'delay'
    with np.load(root/'src/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    with (directory/'checks/delay-trials.csv').open(newline='') as f:
        records = list(csv.DictReader(f))
    published = {r['name']:r for r in records}
    if len(records)!=64 or len(published)!=64:
        raise ValueError('Missing or duplicate observations')
    rows,checks,files = [],[],{}
    for lane,group in plans.items():
        plan_hash = fingerprint(directory/'plans'/(lane+'.json'))
        for extra in group:
            old = parent[extra['condition']]
            a = root/'results'/(old['name']+'.npz')
            b = directory/'results'/(extra['name']+'.npz')
            matched = {}
            with np.load(a) as original,np.load(b) as other:
                check = delay_match(original,other)
                for case,file,z,fid,sha in ((old,a,original,freeze['id'],queue[old['name']][2]),
                                           (extra,b,other,'',plan_hash)):
                    row = published[case['name']]
                    if (json.loads(str(z['case']))!=dict(case,boot=True) or
                            str(z['freeze'])!=fid or str(z['plan_hash'])!=sha
                            or fingerprint(file)!=row['sha256']):
                        raise ValueError('Unregistered archive '+file.name)
                    result = details(z,ref)
                    confirm(row,result)
                    rows.append(result)
                    matched[case['delay']] = (file,result)
            fast,slow = matched[1][1],matched[2][1]
            checks.append(dict(condition=old['condition'],**check,
                               order_changed=fast['order']!=slow['order'],
                               result_10=fast['passed'],result_20=slow['passed'],
                               hold_delta=slow['hold']-fast['hold'],
                               tail_delta=slow['tail_ticks']-fast['tail_ticks']))
            files[old['condition']] = [matched[k] for k in (1,2)]
    if len(files)!=32:
        raise ValueError('Incomplete design')
    write_table(directory/'checks/independent-trials.csv',rows)
    write_table(directory/'checks/independent-pairs.csv',checks)
    print('Independent pairs',len(files),'10/20 passed',
          [sum(r['passed'] for r in rows if r['delay_ms']==d) for d in (10,20)])
    return files


def render(files, label, out):
    """Only accept pairs recovered from a verified, opposite-delay experiment."""
    (a,fast),(b,slow) = files[EXAMPLES[label]]
    if out.exists():
        raise FileExistsError(out)
    names = movie.model_links(movie.MODEL)
    trials = [movie.Trial.read(f,names) for f in (a,b)]
    if (trials[0].frames!=trials[1].frames or trials[0].release!=trials[1].release
            or [t.case['delay'] for t in trials]!=[1,2]):
        raise ValueError('Video would not use synchronized samples')
    mesh = movie.mesh
    mesh.W,mesh.H = movie.W,movie.H
    gl = mesh.gl_context()
    gl.glMatrixMode(0x1701)
    gl.glScalef(mesh.ct.c_float(.86),mesh.ct.c_float(.86),mesh.ct.c_float(1.))
    gl.glMatrixMode(0x1700)
    objects = mesh.geometry(gl,movie.MODEL/'robot.urdf',names)
    objects = [(i,b,m,(.53,.56,.59) if names[i].startswith(('plate','housing','wedge','node'))
                else c) for i,b,m,c in objects]
    frames = trials[0].frames
    width = movie.W*2
    temp = out.with_suffix('.partial.mp4')
    command = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
               '-s',f'{width}x{movie.HEIGHT}','-r','25','-i','-','-an','-vcodec','libx264',
               '-preset','veryfast','-crf','17','-threads','2','-pix_fmt','yuv420p',
               '-movflags','+faststart',str(temp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for frame in range(frames):
            panels = []
            for i,(t,d) in enumerate(zip(trials,(fast,slow))):
                card = movie.panel(gl,objects,t,i,frame,(frames-1)*4)
                card[:42,:319] = movie.INK
                movie.label(card,f"{d['delay_ms']} ms SENSOR   /   {t.case['domain']}",18,33,
                            movie.COLORS[i],.64,2)
                j = 4*frame
                missed = d['first_tick'] is not None and j>=d['first_tick']
                if missed or j>=t.release+121:
                    card[435:464] = movie.INK
                    if missed:
                        cause = (f"YAW TRACKING {d['yaw_pct']:.2f}%" if d['first_cause']=='rw'
                                 else 'FINAL STAND WINDOW')
                        msg = f"MISS   {d['first_tick']/100:.2f} s    /    {cause}"
                    else:
                        msg = 'PASS    /    FULL TRIAL'
                    movie.label(card,msg,18,457,movie.DANGER if missed else movie.COLORS[i],.52)
                if j>=t.release+121:
                    card[505:540] = movie.INK
                    movie.label(card,f"FINAL CONTINUOUS STAND   {d['tail_ticks']*10} ms   /   1000 ms",
                                18,530,movie.DANGER if d['tail_ticks']<100 else movie.LIGHT,.54)
                panels.append(card)
            encoder.stdin.write(np.hstack(panels).tobytes())
    if encoder.returncode:
        raise RuntimeError('Video encoding failed')
    meta = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries',
        'stream=width,height,r_frame_rate,nb_read_frames','-of','json',str(temp)]))['streams'][0]
    if (meta['width'],meta['height'],meta['r_frame_rate'],int(meta['nb_read_frames'])) != (
            width,movie.HEIGHT,'25/1',frames):
        raise ValueError(meta)
    temp.replace(out)
    h = fingerprint(out)
    write_table(out.with_suffix('.csv'),[dict(t.summary,delay_ms=d['delay_ms'],
                movie_sha256=h,sha256=fingerprint(t.path),first_violation=d['first_tick'],
                passed=d['passed']) for t,d in zip(trials,(fast,slow))])
    print(out,meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--render',choices=EXAMPLES)
    args = parser.parse_args()
    files = audit(args.root)
    if args.render:
        render(files,args.render,args.root/'delay'/('delay-'+args.render+'.mp4'))
