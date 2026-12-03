"""Check causal, discounted tick credit against frozen segment scores (no optimizer)."""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import go2_reward_audit as base


class TickCredit:
    """One fixed command segment. A collector minibatch boundary must retain this state."""
    def __init__(self, gamma):
        self.gamma = gamma
        self.discount = 1.
        self.previous = 0.
        self.total_quality = 0.
        self.ticks = 0
        self.contact_failed = False

    def tick(self, quality, *, progress=None, command_speed=None, contact=True):
        self.ticks += 1
        self.total_quality += quality
        self.contact_failed |= not contact
        score = self.total_quality / self.ticks
        if progress is not None:
            score = base.motion_segment_score(progress, abs(command_speed)*.02*self.ticks, score)
        if self.contact_failed:
            score -= 10.
        # Discounted sum telescopes to the current prefix score at any endpoint.
        reward = (score-self.previous)/self.discount
        self.previous = score
        self.discount *= self.gamma
        return reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cts','mpc','trim','baseline','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    gamma = .995
    records = []
    def row(kind, pose, case, segment, control, rewards, expected):
        ret = np.dot(gamma**np.arange(len(rewards)), rewards)
        np.testing.assert_allclose(ret, expected, atol=1e-9, rtol=0)
        records.append(dict(kind=kind,pose=pose,case=case,segment=segment,control=control,
                            gamma=gamma,ticks=len(rewards),discounted=ret,reference=expected))

    with (args.baseline/'walking.csv').open() as f:
        walks = list(csv.DictReader(f))
    for pose in ('home','capture'):
        with np.load(args.cts/f'cts-{pose}.npz') as data:
            trace = data['trace']
        for r in (r for r in walks if r['pose']==pose):
            case,start,ticks = (int(r[k]) for k in ('case','start','ticks'))
            cmd = trace[start,case,13:16]
            axis = np.flatnonzero(cmd)[0]
            for which in ('actual','measured_idle','frozen'):
                t = trace[:,11 if which=='measured_idle' else case]
                if which=='frozen':
                    t = np.repeat(t[start:start+1],len(t),axis=0)
                    t[:,7:13] = 0
                quality = base.motion(t,start,start+ticks,cmd)
                credit = TickCredit(gamma)
                rewards = [credit.tick(q,progress=base.signed_progress(t,start,start+j,axis,cmd[axis]),
                                       command_speed=cmd[axis]) for j,q in enumerate(quality,1)]
                row('walking',pose,case,start,which,rewards,float(r[which+'_v2']))
    with (args.baseline/'braking.csv').open() as f:
        brakes = list(csv.DictReader(f))
    for pose in ('home','capture'):
        with np.load(args.cts/f'cts-{pose}.npz') as data:
            trace = data['trace']
        for r in (r for r in brakes if r['pose']==pose):
            case = int(r['case'])
            start = 500 if case == 12 else 400
            t = trace[:,case]
            h = base.yaw(t[start:start+151,3:7])
            credit = TickCredit(gamma)
            rewards = []
            for index in range(1,len(h)):
                post = t[start+index]
                drift = np.linalg.norm(post[:2]-t[start,:2])
                quality = (4*base.k(drift,.025) + 3*base.k(np.linalg.norm(post[7:9]),.025)
                           + 2*base.k(post[12],.05) + base.k(h[index]-h[0],np.deg2rad(5)))
                rewards.append(credit.tick(quality))
            row('braking',pose,case,start,'actual',rewards,float(r['actual']))
    with (args.baseline/'trim.csv').open() as f:
        trim = {(r['pose'],int(r['case']),r['phase']):r for r in csv.DictReader(f)}
    def check_trim(pose,case,hold,touched,actual,drag,frozen,perfect_drag):
        for phase,sl in [('move',slice(0,hold)),('hold',slice(hold,None)),('both',slice(None))]:
            r = trim[pose,case,phase]
            for name,quality in [('actual',actual),('matched_drag',drag),('frozen',frozen),
                                 ('perfect_body_drag',perfect_drag)]:
                credit = TickCredit(gamma)
                contact = touched if name in ('actual','matched_drag') else np.ones_like(touched)
                rewards = [credit.tick(q,contact=c) for q,c in zip(quality[sl],contact[sl])]
                row('trim',pose,case,phase,name,rewards,float(r[name+'_v3']))
            length = len(actual[sl])
            for lift in range(length):
                credit = TickCredit(gamma)
                rewards = [credit.tick(0. if i==lift else 10.,contact=i!=lift) for i in range(length)]
                row('trim',pose,case,phase,f'lift_{lift}',rewards,float(r['one_tick_lift_v3_max']))
    base.trimming(args.trim,args.mpc,audit_ticks=check_trim)
    with args.output.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(len(records),max(abs(r['discounted']-r['reference']) for r in records))


if __name__ == '__main__':
    main()
