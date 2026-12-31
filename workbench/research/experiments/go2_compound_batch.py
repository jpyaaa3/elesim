"""GPU physics, CPU CTS and on-policy PPO. Stage next to go2_compound_trial.py.

Eight lanes share foot material. Two independent scene resets, one policy
version and one optimizer call form a 16-episode update. Use a fresh process
for each parity run, training block or checkpoint evaluation.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

if __package__:
    from .go2_compound_trial import command, ORDER
    from .go2_compound_boot import FEET, ServoSettings, set_foot_friction, _ban_prediction
    from .go2_compound_residual import ResidualPPO, episode_from_rows, STAND_Q, LEG_ORDER, CTS_SHA256
else:
    from go2_compound_trial import command, ORDER
    from go2_compound_boot import FEET, ServoSettings, set_foot_friction, _ban_prediction
    from go2_compound_residual import ResidualPPO, episode_from_rows, STAND_Q, LEG_ORDER, CTS_SHA256

B = len(ORDER)
MOVE, STOP = 350, 220
COMMANDS = np.stack([command(key) for key in ORDER])
SELECTION = (.97, 1.03)


def variation(rng):
    while True:
        scale = float(rng.uniform(.95, 1.05))
        if not np.isclose(scale, [.95, .97, .98, 1., 1.02, 1.03, 1.05], rtol=0., atol=1e-6).any():
            return scale


def measured_stand(s, ref):
    local = np.einsum('bij,bkj->bki', s.rot.as_matrix(), s.feet-s.pos[:,None])
    return ((s.loads.min(1)>5) & (np.ptp(s.feet[:,:,2], axis=1)<.01)
            & (abs(s.rpy[:,:2]).max(1)<=.06) & (np.linalg.norm(s.world_velocity,axis=1)<.02)
            & (np.linalg.norm(s.omega,axis=1)<.08)
            & (abs(s.q-ref['joints']).max(1)<=np.deg2rad(3))
            & (np.linalg.norm(local[:,:,:2]-ref['feet'][:,:2],axis=2).max(1)<=.01)
            & (abs(s.pos[:,2]-ref['body'][2])<=.01)
            & (abs(s.rpy[:,:2]-ref['rpy'][:2]).max(1)<=np.deg2rad(1)))


def packed_state(packet):
    if not np.isfinite(packet).all():
        raise FloatingPointError('Nonfinite physics measurement')
    pos, quat, vel, ang, q, dq, feet, fq, loads = np.split(packet,[3,7,10,13,25,37,49,65],axis=1)
    rot = Rotation.from_quat(quat[:,[1,2,3,0]]).inv()
    offset = Rotation.from_quat(fq.reshape(-1,4)[:,[1,2,3,0]]).apply([-.002,0,0])
    return SimpleNamespace(pos=pos, rot=rot, rpy=rot.inv().as_euler('xyz'),
                           world_velocity=vel, omega=rot.apply(ang), q=q, dq=dq,
                           feet=feet.reshape(-1,4,3)+offset.reshape(-1,4,3), loads=loads)


def metrics(rows, fault):
    """Screening only. Final acceptance uses the single-scene audited trial."""
    result = dict(ticks=len(rows)-1, fault=bool(fault),
                  tilt=float(abs(rows[:,4:6]).max()),
                  home=bool(not fault and len(rows)==MOVE+STOP+1 and rows[-100:,9].all()),
                  linear=None, yaw=None, cross_mps=None, passed=False)
    if len(rows)>MOVE:
        psi = np.unwrap(np.deg2rad(rows[:MOVE+1,6]))
        theta = .5*(psi[:-1]+psi[1:])
        dx,dy = np.diff(rows[:MOVE+1,1:3],axis=0).T
        body = np.stack((dx*np.cos(theta)+dy*np.sin(theta),dy*np.cos(theta)-dx*np.sin(theta)))
        v = 100*body[:,150:].mean(1)
        cmd = rows[0,56:59]
        axis = int(cmd[1]!=0)
        lin = v[axis]/cmd[axis]
        yaw = 100*np.diff(psi)[150:].mean()/cmd[2]
        result.update(linear=float(lin), yaw=float(yaw), cross_mps=float(v[1-axis]),
                      passed=bool(not fault and .9<=lin<=1.1 and .9<=yaw<=1.1 and
                                  result['tilt']<=10 and rows[-50:,9].all()))
    return result


class Plant:
    def __init__(self, ab, cfg, predict):
        self.attempts = _ban_prediction()
        self.stop_predict = predict
        self.settings = ServoSettings.from_config(cfg.go2_locomotion_config)
        urdf = ab.MODEL/'robot.physics.urdf'
        if sha256(urdf.read_bytes()).hexdigest()!=ab.URDF_HASH:
            raise ValueError('URDF changed')
        root = Path(__file__).parent/'home_gait'
        cts = root/'diagonal_cts.pt'
        if sha256(cts.read_bytes()).hexdigest()!=CTS_SHA256:
            raise ValueError('CTS changed')
        np.testing.assert_array_equal(ab.REF,STAND_Q)
        ab.gs.init(backend=ab.gs.gpu, logging_level='warning', seed=71)
        self.scene, r, self.legs, names, self.arms = ab.build_plant(urdf,lanes=B)
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        self.robot, self.floor = r, ab.trial_floor
        self.indices = np.asarray(self.legs)[LEG_ORDER].tolist()
        self.feet = [r.get_link(name) for name in FEET]
        self.foot_ids = [f.idx_local for f in self.feet]
        self.gait = SimpleNamespace(frames=np.zeros((B,5,45),np.float32), action=np.zeros((B,12)),
                                    cts=np.tile(STAND_Q,(B,1)),
                                    diagonal_actor=torch.jit.load(str(cts), map_location='cpu').eval())
        with np.load(root/'loaded_stand.npz',allow_pickle=False) as f:
            self.ref = dict(f)
        arm_names = ['j_plate_housing','j_housing_wedge','j_wedge_node0'] + [
            f'j_node{i}_node{i+1}' for i in range(9)]
        self.active = [self.arms[names.index(key)] for key in arm_names]
        home = ab.POSES['home']
        self.bounds = np.repeat(home,[1,1,5,5])
        arm = np.zeros(len(names))
        arm[[names.index(key) for key in arm_names]] = self.bounds
        self.arm = torch.as_tensor(np.tile(arm,(B,1)),device=ab.gs.device,dtype=ab.gs.tc_float)
        self.zero = torch.zeros_like(self.arm)
        self.configure = ab.configure_position_gains
        self.stand = np.tile(STAND_Q[LEG_ORDER],(B,1))
        print('BATCH_READY', ab.URDF_HASH, 'legs',self.indices,'arm',self.active,flush=True)

    def prescribe(self):
        self.robot.set_dofs_velocity(self.zero,dofs_idx_local=self.arms,skip_forward=True)
        self.robot.set_dofs_position(self.arm,dofs_idx_local=self.arms,zero_velocity=False)

    def reset(self, scale):
        r, settings = self.robot, self.settings
        self.scene.reset()
        r.set_dofs_kp(np.full(12,settings.stand_kp),dofs_idx_local=self.indices)
        r.set_dofs_kv(np.full(12,settings.stand_kv),dofs_idx_local=self.indices)
        for kind in ('armature','damping','frictionloss'):
            expected = getattr(settings,'joint_'+kind)
            getattr(r,'set_dofs_'+kind)(np.full(12,expected),dofs_idx_local=self.indices)
            read = getattr(r,'get_dofs_'+kind)(dofs_idx_local=self.indices)
            np.testing.assert_allclose(read.detach().cpu().numpy(),expected,atol=1e-7)
        self.mu = set_foot_friction(r,settings.physical_friction,scale)
        r.set_dofs_position(self.stand,dofs_idx_local=self.indices)
        r.set_dofs_position(self.arm,dofs_idx_local=self.arms)
        self.configure(r,self.arms,self.active[:1])
        r.control_dofs_position(self.arm,dofs_idx_local=self.arms)
        r.set_dofs_limit(self.bounds,self.bounds,dofs_idx_local=self.active)
        for _ in range(180):
            self.prescribe()
            r.control_dofs_position(self.stand,dofs_idx_local=self.indices)
            self.scene.step()
        self.arm0 = r.get_dofs_position(dofs_idx_local=self.arms).detach().cpu().numpy().copy()
        r.set_dofs_kp(self.ref['kp'][LEG_ORDER],dofs_idx_local=self.indices)
        r.set_dofs_kv(self.ref['kd'][LEG_ORDER],dofs_idx_local=self.indices)

    def capture(self):
        c = self.robot.get_contacts(with_entity=self.floor,is_padded=True)
        normal = c['force_a'][...,2].abs()*c['valid_mask']
        return torch.stack([(normal*((c['link_a']==f.idx)|(c['link_b']==f.idx))).sum(-1)
                            for f in self.feet],dim=-1)

    def sample(self, loads):
        r = self.robot
        tensors = (r.get_pos(),r.get_quat(),r.get_vel(),r.get_ang(),
                   r.get_dofs_position(dofs_idx_local=self.legs),r.get_dofs_velocity(dofs_idx_local=self.legs),
                   r.get_links_pos(links_idx_local=self.foot_ids),
                   r.get_links_quat(links_idx_local=self.foot_ids),loads)
        packet = torch.cat([x.reshape(B,-1) for x in tensors],dim=1).detach().cpu().numpy()
        return packed_state(packet.astype(float))

    def rollout(self, policy, scale, explore):
        start = perf_counter()
        self.reset(scale)
        gait = self.gait
        policy.reset(gait=gait)
        loads = self.capture()
        records = []
        rows = np.empty((MOVE+STOP+1,B,59))
        traces = np.empty((MOVE+STOP,B,39))
        failed = np.full(B,-1)
        zero = np.zeros_like(COMMANDS)
        for k in range(MOVE+STOP+1):
            self.prescribe()
            s = self.sample(loads)
            u = COMMANDS if k<MOVE else zero
            rows[k] = np.column_stack((np.full(B,k),s.pos,np.rad2deg(s.rpy),zero[:,:2],
                                       measured_stand(s,self.ref),s.loads,s.world_velocity,
                                       s.omega,s.q,s.dq,s.feet.reshape(B,12),u))
            fail = (s.pos[:,2]<.20)|(abs(s.rpy[:,:2]).max(1)>.55)
            failed[(failed<0)&fail] = k
            if k==0 and fail.any():
                raise RuntimeError('Initial body envelope violation')
            if k==MOVE+STOP or (failed>=0).all():
                break
            if k%2==0:
                if k<MOVE:
                    draw = policy.predict(gait,s,u,explore=explore)
                    records.append(draw)
                    actual = draw.command
                else:
                    self.stop_predict(gait,s,u,False)
                    actual = u
            demand = 20*(gait.cts-s.q)-.5*s.dq
            tau = np.clip(demand,np.clip(23.5*(-1-s.dq/30),-23.5,0),
                          np.clip(23.5*(1-s.dq/30),0,23.5))
            tau[failed>=0] = 0
            traces[k] = np.column_stack((actual,demand,tau,gait.action))
            self.robot.control_dofs_force(tau[:,LEG_ORDER],dofs_idx_local=self.indices)
            self.scene.step()
            loads = self.capture()
        if self.attempts:
            raise RuntimeError(self.attempts)
        episodes, table, data = [], [], {}
        for i,key in enumerate(ORDER):
            fault = failed[i]>=0
            last = failed[i] if fault else MOVE+STOP
            lane = rows[:last+1,i]
            if explore:
                episodes.append(episode_from_rows(records,lane,fault=fault,lane=i))
            table.append(dict(key=key,scale=scale,mu=self.mu.tolist(),**metrics(lane,fault)))
            data[key] = dict(rows=lane,trace=traces[:last,i],arm0=self.arm0[i],mu=self.mu,
                             attempts=self.attempts, fault='body_envelope' if fault else '')
        print('ROLLOUT',policy.version,scale,'faults',failed.tolist(),
              'seconds',round(perf_counter()-start,3),flush=True)
        return episodes, table, data


def write_json(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


@torch.no_grad()
def identical_inputs(cts, rows):
    """Compare deployed GEMV and batched CTS on exactly the same 5-frame histories."""
    gait = SimpleNamespace(frames=np.zeros((B,5,45),np.float32), action=np.zeros((B,12)),
                           cts=np.tile(STAND_Q,(B,1)), diagonal_actor=cts)
    policy = ResidualPPO()
    errors = np.zeros(B)
    for r in rows[:MOVE:2]:
        s = SimpleNamespace(q=r[:,20:32], dq=r[:,32:44], omega=r[:,17:20], loads=r[:,10:14],
                            world_velocity=r[:,14:17],
                            rot=Rotation.from_euler('xyz',r[:,4:7],degrees=True).inv())
        policy.predict(gait,s,r[:,56:59])
        for i in range(B):
            h = torch.from_numpy(gait.frames[i:i+1])
            latent = cts.student_encoder(h.flatten(1))
            action = cts.actor(torch.cat((latent,h[:,-1]),dim=1)).numpy()
            errors[i] = max(errors[i], float(abs(action[0]-gait.action[i]).max()))
    if errors.max()>1e-5:
        raise RuntimeError(f'CTS batch parity failed: {errors}')
    return errors


def compare(reference, data, out, prefix='ref-B'):
    comparison = []
    for key, lane in data.items():
        with np.load(reference/f'{prefix}-{key}.npz',allow_pickle=False) as f:
            a,b = f['rows'],lane['rows']
            if not np.array_equal(a[0,56:59], b[0,56:59]):
                raise ValueError('Command mismatch')
            ref, bat = metrics(a,bool(f['fault'].item())), metrics(b,bool(lane['fault']))
            n = min(len(a),len(b))
            first = (np.max(abs(f['trace'][0,27:]-lane['trace'][0,27:]))
                     if 'trace' in f and len(f['trace']) else None)
            comparison.append(dict(key=key,arm0_max=abs(f['arm0']-lane['arm0']).max(),
                                   q0_max_rad=abs(a[0,20:32]-b[0,20:32]).max(),
                                   dq0_max=abs(a[0,32:44]-b[0,32:44]).max(),
                                   body0_max=abs(a[0,1:7]-b[0,1:7]).max(),
                                   loads0_max=abs(a[0,10:14]-b[0,10:14]).max(),
                                   first_action_max=first,matched_ticks=n-1,
                                   pos_max_m=np.linalg.norm(a[:n,1:4]-b[:n,1:4],axis=1).max(),
                                   **{'single_'+k:v for k,v in ref.items()},
                                   **{'batch_'+k:v for k,v in bat.items()}))
    with (out/'parity.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=comparison[0].keys())
        writer.writeheader()
        writer.writerows(comparison)
    print('PARITY',comparison,flush=True)


def evaluate(plant, policy, out, scales, reference=None, prefix='ref-B'):
    out.mkdir(parents=True,exist_ok=True)
    reports = []
    for i,scale in enumerate(scales):
        _, report, data = plant.rollout(policy,scale,False)
        reports.extend(report)
        for key,lane in data.items():
            np.savez_compressed(out/f'batch-{i}-{key}.npz',scale=scale,**lane)
        if scale==1.:
            shortest = min(len(lane['rows'])-1 for lane in data.values())
            rows = np.stack([data[key]['rows'][:shortest] for key in ORDER],axis=1)
            error = identical_inputs(plant.gait.diagonal_actor,rows)
            print('SAME_INPUT_ERROR',error,flush=True)
            write_json(out/'identical-inputs.json',dict(ticks=min(MOVE,shortest),max_abs=error.tolist()))
        if reference and scale==1.:
            compare(reference,data,out,prefix)
    write_json(out/'metrics.json',reports)
    print('EVALUATED',policy.version,'home',sum(r['home'] for r in reports),
          'passed',sum(r['passed'] for r in reports),flush=True)
    return reports


def train(plant, policy, out, end):
    if not policy.version<end<=16:
        raise ValueError('Require version < end <= 16')
    blocks = list(policy.metadata.get('updates',[]))
    while policy.version<end:
        episodes, train_table = [], []
        for scale in (1.,variation(policy.env_rng)):
            batch, report, _ = plant.rollout(policy,scale,True)
            episodes.extend(batch)
            train_table.extend(report)
        if len(episodes)!=2*B:
            raise ValueError('Incomplete update')
        update = policy.update(episodes)
        print('UPDATE',policy.seed,update,flush=True)
        blocks.append(dict(update=update,train=train_table))
        policy.save(out/'latest.pt',dict(updates=blocks,order=ORDER,stop='B'))
        if policy.version%4==0:
            version = out/f'v{policy.version:02d}'
            checks = evaluate(plant,policy,version,SELECTION)
            blocks[-1]['selection'] = checks
            policy.save(version/'policy.pt')
            blocks[-1]['sha256'] = sha256((version/'policy.pt').read_bytes()).hexdigest()
            policy.save(out/'latest.pt')
        write_json(out/'updates.json',blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('parity','train','evaluate'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--prefix',default='ref-B')
    parser.add_argument('--seed',type=int,choices=(1215011,1215012))
    parser.add_argument('--end',type=int,default=4)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--branch',choices=('command','joint'))
    args = parser.parse_args()
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0,str(Path(__file__).parent))
    import go2_flat_ab as ab
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    cfg = ab.load_app_config('/opt/elesim/config/config.yaml',mode='remote')
    args.out.mkdir(parents=True,exist_ok=True)
    plant = Plant(ab,cfg,predict)
    if args.resume:
        policy = ResidualPPO.load(args.resume)
        if ((args.seed and policy.seed!=args.seed) or (args.branch and args.branch!=policy.branch)
                or args.mode=='parity' or policy.arm):
            raise ValueError('Resume settings mismatch')
    else:
        policy = ResidualPPO(args.seed or 1215011,args.branch or 'command')
    if args.mode=='train':
        train(plant,policy,args.out,args.end)
    elif args.mode=='parity':
        evaluate(plant,policy,args.out,(1.,.99),args.reference,args.prefix)
    else:
        evaluate(plant,policy,args.out,SELECTION)


if __name__=='__main__':
    main()
