"""Physical equivalence of a frozen parent and the untrained student on three public entries."""
from hashlib import sha256

import numpy as np
import torch

from . import go2_teacher96_live as live
from . import go2_teacher96_student as student
from .go2_teacher96_action import confirmed_support


class StudentProbe(live.Controller):
    def __init__(self, row):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(226102)
            with torch.device("cpu"):
                self.net = student.Student(approved=np.arange(9)<6).eval()
        self.encoder = student.Encoder()
        self.memory = None
        self.stamp = None
        self.permitted = 0
        self.hash = sha256()
        super().__init__(dict(row,local_begin=0,local_end_exclusive=int(row["end_exclusive"])),
                         "zero",None,[])

    def observe_arm(self, k, sense):
        live.require(len(sense)==26 and sense[0]==sense[1]==k,"unverified delivered arm clock")
        self.stamp = k
        self.arm = student.arm_axes(sense[2:14]), student.arm_axes(sense[14:])

    @torch.inference_mode()
    def decide(self,k,sample,obs,phase,target,prior):
        live.require(k==self.stamp and len(self.replay)==k,"skipped student frame")
        support = confirmed_support(obs,self.obs,phase)
        frame = self.encoder.step(k,feedback=obs,arm_q=self.arm[0],arm_dq=self.arm[1],
                                  sensor_stamps=np.full(4,k),valid=np.ones(4,bool),
                                  support=support,phase=phase,previous_residual=np.zeros(9),
                                  limited=np.zeros(9,bool),eligible=np.arange(9)<6)
        with torch.device("cpu"):
            out = self.net(torch.from_numpy(frame.features)[None,None],
                           torch.from_numpy(frame.decision)[None,None],
                           first_tick=k,hidden=self.memory)
            self.memory = out.hidden
            action = out.action[0,0].numpy().copy()
            live.require(not action.any() and torch.isfinite(self.memory).all().item(),
                         "untrained residual changed or invalid")
        self.permitted += int(frame.decision.any())
        self.hash.update(frame.features.tobytes())
        self.replay.append(action)
        return super().decide(k,sample,obs,phase,target,prior)


def verify(a, plan, row, ab):
    rank = int(row["rank"])
    live.require(rank in (5,2,24), "unregistered zero check")
    folder = a.output/f"{rank:03d}"
    folder.mkdir()
    case, = [c for c in plan if c["name"]==row["source"] and c["robust"]["sha256"]==row["actor_sha256"]]
    live.require(case["split"]==row["split"] and case["domain"]=="gen2-arm"
                 and not case.get("delay",0), "unsupported source")
    original=a.base/row["relative_to_bound320"]
    live.require(sha256(original.read_bytes()).hexdigest()==row["sha256"], "different public source")
    bundle = live.setup(a,plan,ab)
    p,t = folder/"P.npz", folder/"zero.npz"
    live.capture(bundle,case,p)
    actor = StudentProbe(row)
    live.capture(bundle,case,t,actor)
    with np.load(t,allow_pickle=False) as z:
        n = len(z["write"])
        live.require(n==len(actor.replay) and not z["teacher_active"].any()
                     and not z["teacher_action"].any(), "invalid action or incomplete clock")
    drift, changes = live.match(original,p), live.match(p,t)
    stats = dict(rank=rank,source=row["sha256"],ticks=n,eligible=actor.permitted,
                 observations=actor.hash.hexdigest(),parent_drift=drift,different=changes,
                 equal=not (drift or changes) and n==int(row["end_exclusive"]) and actor.permitted>0)
    print("ZERO",stats,flush=True)
    return stats
