"""Public arm-motion and wrench probes. Never part of a sealed evaluation."""
from hashlib import sha256
import json
import numpy as np

if __package__:
    from .go2_gen2_wrench import apply_wrench, pulse
else:
    from go2_gen2_wrench import apply_wrench, pulse


def trajectory(case):
    if "gen2_brake_sweep" in case:
        if case.get("split") == "train":
            if __package__:
                from .go2_gen2_surface_field_path import training_path as checked_path
            else:
                from go2_gen2_surface_field_path import training_path as checked_path
        elif __package__:
            from .go2_gen2_grip_sweep import checked_path
        else:
            from go2_gen2_grip_sweep import checked_path
        full = checked_path(case)
        return full[181:182+case["gen2_brake_sweep"]["last"]].copy()
    data=case["gen2_probe"]
    q=np.asarray(data["q"],dtype="<f8")
    half=data["half_ticks"] if case.get("gen2_first") else 150
    if type(half) is not int or half<1 or q.shape != (2*half+1,4) or not np.isfinite(q).all() or sha256(q.tobytes()).hexdigest()!=data["target_sha256"]:
        raise ValueError("invalid registered arm samples")
    if not (data["sim_samples"]["accepted"] and data["legacy_segment"]["accepted"]
            and data["pilot_tickwise"]["accepted"] and min(data["body_floor_min_mm"])>20):
        raise ValueError("missing collision clearance")
    return q


class WrenchTrace:
    def __init__(self,scene,robot,ab,trace_substeps):
        self.trace_substeps=trace_substeps
        self.rigid=scene.sim.rigid_solver
        self.robot=robot
        self.ab=ab
        self.link=robot.get_link("base")
        self.commands=[]
        self.readings=[]
        self.residuals=[]
        self.origin=[]
        self.kernels=[]
        self._restore=None

    def _read(self,field):
        from genesis.utils.misc import qd_to_torch
        raw=getattr(self.rigid.dyn_state.links,field)
        value=qd_to_torch(raw,transpose=True,copy=False)[0,self.link.idx]
        return self.ab.array(value).copy()

    def wrench(self):
        # Solver arrays store inverse dynamics loads at the root COM.
        return -np.r_[self._read("cfrc_applied_vel"),self._read("cfrc_applied_ang")]

    def inject(self,k,link,point,force):
        self.link=link
        if self.trace_substeps and "substep" in vars(self.rigid):
            raise RuntimeError("unexpected solver hook")
        shift=self._read("root_COM")
        cmd=apply_wrench(self.robot,self.ab,link.name,point,force)
        cmd["tick"]=k
        self.commands.append(cmd)
        self.origin.append(shift)
        self.readings.append([self.wrench()])
        if self.trace_substeps:
            # A Python hook changes kernel selection. Keep the unhooked twin.
            step=self.rigid.substep
            def observe(*args,**kwargs):
                self.readings[-1].append(self.wrench())
                return step(*args,**kwargs)
            self._restore=observe
            self.rigid.substep=observe

    def after(self,k):
        if self._restore is not None:
            if vars(self.rigid).get("substep") is not self._restore:
                raise RuntimeError("substep restore mismatch")
            del self.rigid.substep
            self._restore=None
        if self.commands and self.commands[-1]["tick"]==k:
            self.residuals.append(self.wrench())

    def export(self):
        return dict(g2_applied=np.asarray(self.readings),g2_cleared=np.asarray(self.residuals),
                    g2_origin=np.asarray(self.origin),g2_wrench=json.dumps(self.commands),
                    g2_motion=np.asarray(self.kernels))


class Probe(WrenchTrace):
    def __init__(self,case,scene,robot,ab):
        self.q=trajectory(case)
        self.data=case["gen2_probe"]
        super().__init__(scene,robot,ab,self.data["trace_substeps"])
        self.forces=pulse([0.,1.,0.],.3,10)

    def before(self,k,moving):
        self.kernels.append([k,int(moving),int(hasattr(self.rigid,"stage_prescribed"))])
        start=self.data["pulse_tick"]
        if start is None or not start<=k<start+len(self.forces):
            return
        self.inject(k,self.link,self.data["point"],self.forces[k-start])
