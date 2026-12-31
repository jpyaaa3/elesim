"""Read-only instrumentation for standalone public MPPI trials on the 1206 Sim.

Install after the trial's Audit, once per controller. Reset before each trial,
then call begin(k) before the command and record(audit) immediately after step.
Neither a completed device wait nor a previous ticket by itself proves use.
"""
from collections import Counter
from hashlib import sha256
import json

import numpy as np


TICK_COLUMNS = ("tick", "owner", "calls", "writes", "position", "torque", "due", "support",
                "predicted", "pending", "recovery", "fault", "output_match", "settling",
                "brake_pending", "step")
PATHS = ("solve", "dispatch_measured", "prepare_prediction")


def _mask(contacts):
    return sum(1 << i for i,x in enumerate(np.asarray(contacts)[:,0]) if x)


class TeacherAudit:
    """Wrap public solver entrypoints and the device callback without calling them extra times."""

    def __init__(self, controller):
        self.c = controller
        self.reset()
        solver = controller._solver
        for name in PATHS:
            setattr(solver,name,self._request(name,getattr(solver,name)))
        device = solver._solver
        device.dispatch_control = self._dispatch(device.dispatch_control)
        solver.reset = self._reset_solver(solver.reset)
        controller.step = self._controller_step(controller.step)
        controller._torques = self._torques(controller._torques)

    def reset(self):
        # This resets only the observer. The existing trial resets the simulator.
        self.tick = self.current = None
        self.serial = 0
        self.events, self.ticks, self.forces, self.outputs = [], [], [], []
        self.pending = 0
        self.open = set()

    def begin(self,k):
        if self.tick is not None or k != len(self.ticks):
            raise ValueError("missing teacher control tick")
        self.tick = int(k)
        self.calls = self.torque = self.support = self.due = self.predicted = 0
        self.brake = 0
        self.step = -1
        self.recovery = self._recovery()

    def _recovery(self):
        c = self.c
        return (int(bool(getattr(c,"_walking_recovery",False)))
                | 2*int(bool(getattr(c,"_stand_recovery",False)))
                | 4*int(getattr(c,"_brake_step",None) is not None))

    def _event(self,op,ticket=0,**values):
        self.events.append(dict(tick=-1 if self.tick is None else self.tick,
                                op=op,ticket=ticket,**values))

    def _controller_step(self,method):
        def call(*args,**kwargs):
            if self.tick is not None:
                self.calls += 1
            return method(*args,**kwargs)
        return call

    def _torques(self,method):
        def call(sample,*args,**kwargs):
            if self.tick is not None:
                self.torque += 1
                self.support = _mask(sample.contacts)
                self.step = int(self.c._step_i)
                self.brake = int(bool(self.c._brake_force_pending))
                self.due = int(self.c._force_solve_due(sample.contacts[:,0]))
                used = self.c.lookahead_counts["applied"]
            result = method(sample,*args,**kwargs)
            if self.tick is not None:
                self.predicted = int(self.c.lookahead_counts["applied"]-used)
            return result
        return call

    def _reset_solver(self,method):
        def call(*args,**kwargs):
            self._event("reset")
            return method(*args,**kwargs)
        return call

    def _guard(self,method,op,ticket):
        def call(*args,**kwargs):
            try:
                result = method(*args,**kwargs)
            except Exception as exc:
                self._event("error",ticket,where=op,reason=type(exc).__name__)
                raise
            if op == "device":
                self._event(op,ticket,status=int(result[3]))
            elif op == "accepted":
                force = np.asarray(result)
                valid = force.shape == (4,3) and bool(np.isfinite(force).all())
                self._event(op,ticket,force=force.tolist() if valid else None)
                self.open.discard(ticket)
            else:
                self._event(op,ticket)
            return result
        return call

    def _dispatch(self,method):
        def call(*args,**kwargs):
            ticket = self.current or 0
            self._event("submit",ticket)
            receive,wait = method(*args,**kwargs)
            return (self._guard(receive,"device",ticket),
                    self._guard(wait,"wait",ticket) if callable(wait) else wait)
        return call

    def _request(self,name,method):
        def call(sample,*args,**kwargs):
            self.serial += 1
            ticket = self.serial
            self._event(name,ticket,support=_mask(sample.contacts))
            self.open.add(ticket)
            self.current = ticket
            try:
                if name == "solve":
                    return self._guard(method,"accepted",ticket)(sample,*args,**kwargs)
                result = method(sample,*args,**kwargs)
                if name == "dispatch_measured":
                    return self._guard(result,"accepted",ticket)
                receive,wait = result
                accepted = self._guard(receive,"accepted",ticket)
                accepted.teacher_ticket = ticket
                return accepted,wait
            finally:
                self.current = None
        return call

    def record(self,audit):
        if self.tick is None:
            raise ValueError("missing teacher begin")
        c = self.c
        prediction = getattr(c,"_prediction",None)
        self.pending = 0 if prediction is None else getattr(prediction.receive,"teacher_ticket",-1)
        for ticket in sorted(self.open-{self.pending}):
            self._event("unused",ticket)
            self.open.remove(ticket)
        position = audit.kind == "position"
        match = position or (audit.kind=="force" and np.allclose(
            audit.output,c._tau_hold,rtol=1.e-7,atol=1.e-7))
        self.ticks.append([self.tick,audit.owner,self.calls,audit.writes,int(position),self.torque,
                           self.due,self.support,self.predicted,self.pending,
                           self.recovery | self._recovery(),int(c._faulted),int(match),
                           int(c._settling),self.brake,self.step])
        self.forces.append(np.stack((c._force_requested,c._forces)).copy())
        self.outputs.append(np.asarray(audit.output).copy())
        self.tick = None

    def export(self):
        if self.tick is not None:
            raise ValueError("incomplete teacher control tick")
        ticks = np.asarray(self.ticks,dtype=np.int64).reshape(-1,len(TICK_COLUMNS))
        force = np.asarray(self.forces,dtype=float).reshape(-1,2,4,3)
        report = _summary(ticks,force,self.events)
        return dict(teacher_ticks=ticks,teacher_force=force,
                    teacher_output=np.asarray(self.outputs,dtype=float).reshape(-1,12),
                    teacher_events=json.dumps(self.events,allow_nan=False),
                    teacher_audit=json.dumps(report,sort_keys=True,allow_nan=False))


def _summary(ticks,force,events):
    """Match every control result to its own submission, reset epoch and support."""
    n = len(ticks)
    if (ticks.shape != (n,len(TICK_COLUMNS)) or ticks.dtype.kind not in "iu"
            or force.shape != (n,2,4,3) or not np.array_equal(ticks[:,0],np.arange(n))):
        raise ValueError("malformed teacher trace")
    by_tick = [[] for _ in range(n)]
    bad, fallback, recovery, faults, unknown, fresh = set(),set(),[],[],[],[]
    tickets, discarded, used = {}, [], []
    counts = Counter()
    prior = -1
    for event in events:
        k = event["tick"]
        if type(k) is not int or not prior <= k < n:
            raise ValueError("wrong solver event clock")
        prior = k
        counts[event["op"]] += 1
        if k < 0:
            if event["op"] != "reset":
                bad.add(k)
        else:
            by_tick[k].append(event)
    epoch = 0
    held, last_step = None,-1
    for k,row in enumerate(ticks):
        t = dict(zip(TICK_COLUMNS,map(int,row),strict=True))
        if t["recovery"]:
            recovery.append(k)
        if t["fault"]:
            faults.append(k)
        if any(t[f]!=1 for f in ("writes","calls","owner","output_match")):
            fallback.add(k)
        if not np.isfinite(force[k]).all():
            bad.add(k)
        accepted = []
        for e in by_tick[k]:
            op,i = e["op"],e["ticket"]
            if op == "reset":
                epoch += 1
                held = None
                continue
            if op in PATHS:
                if i in tickets or i <= 0:
                    bad.add(k)
                tickets[i] = dict(start=k,path=op,epoch=epoch,support=e["support"],events=[])
                continue
            if i not in tickets:
                bad.add(k)
                continue
            entry = tickets[i]
            history = entry["events"]
            predict = entry["path"]=="prepare_prediction"
            if op == "unused":
                # A waited lookahead can be invalidated by new contacts, command
                # or brake reset. Its old result is deliberately never fetched.
                if not predict or (history!=["submit","wait"] and "error" not in history):
                    bad.add(k)
                discarded.append(i)
            elif op == "error":
                fallback.add(k)
            elif op == "accepted":
                expected = ["submit","wait","device"] if predict else ["submit","device"]
                if (history!=expected or entry["start"]+int(predict)!=k
                        or entry["epoch"]!=epoch or e["force"] is None):
                    bad.add(k)
                else:
                    accepted.append((i,e["force"]))
            elif op == "device":
                if e["status"]!=0:
                    bad.add(k)
            elif op not in ("submit","wait") or entry["start"]!=k:
                bad.add(k)
            history.append(op)
        pending = t["pending"]
        if pending:
            entry = tickets.get(pending)
            if (not entry or entry["path"]!="prepare_prediction" or entry["start"]!=k
                    or entry["events"]!=["submit","wait"]):
                bad.add(k)
        if t["position"]:
            if accepted or t["torque"]:
                bad.add(k)
            held = None
        else:
            if t["due"]:
                held = None
                if len(accepted)==1:
                    i,force_in = accepted[0]
                    entry = tickets[i]
                    predicted = entry["path"]=="prepare_prediction"
                    if (entry["support"]==t["support"] and entry["epoch"]==epoch
                            and t["predicted"]==int(predicted)
                            and (predicted or np.array_equal(force[k,0],force_in))):
                        held = i
            elif (accepted or t["predicted"] or held is None or not k
                  or t["step"]!=last_step+1 or t["support"]!=tickets[held]["support"]
                  or not np.array_equal(force[k],force[k-1])):
                held = None
            if (not t["support"] or t["torque"]!=1 or held is None
                    or k in bad or k in fallback or t["fault"]):
                unknown.append(k)
                held = None
            elif t["due"]:
                fresh.append(k)
        used.append(held or 0)
        last_step = t["step"]
    outstanding = [i for i,entry in tickets.items()
                   if not entry["events"] or entry["events"][-1] not in ("accepted","unused")]
    ok = bool(fresh) and not (unknown or fallback or faults or recovery or outstanding or bad)
    return dict(eligible=ok,counts=dict(counts),fresh_ticks=fresh,force_ticket=used,
                force_sha256=sha256(force.tobytes()).hexdigest(),
                source_ticks=[tickets[i]["start"] if i else -1 for i in used],
                unconfirmed_force_ticks=unknown,discarded=discarded,outstanding=outstanding,
                fallback_ticks=sorted(fallback),recovery_ticks=recovery,fault_ticks=faults,
                invalid_ticks=sorted(bad))


def verify(z):
    """Recompute the verdict without trusting the saved eligibility field."""
    ticks = z["teacher_ticks"]
    events = json.loads(str(z["teacher_events"]))
    result = _summary(ticks,z["teacher_force"],events)
    if result != json.loads(str(z["teacher_audit"])):
        raise ValueError("teacher solver evidence disagrees with summary")
    if z["teacher_output"].shape != (len(ticks),12):
        raise ValueError("missing leg writer samples")
    if "write" in z:
        writes = z["write"]
        if (writes.shape != (len(ticks),19) or not np.array_equal(writes[:,:2],ticks[:,[3,4]])
                or not np.array_equal(writes[:,-12:],z["teacher_output"])
                or not np.isfinite(writes).all()):
            raise ValueError("different teacher writer")
        if result["eligible"]:
            # The pre-existing trial observer counts callback invocations for
            # measured and predicted results. Its synchronous solve has no
            # outer receive callback, though the device still returns once.
            calls = np.zeros((len(ticks),5),int)
            paths = {}
            for event in events:
                k,op,i = event["tick"],event["op"],event["ticket"]
                if op in PATHS:
                    calls[k,PATHS.index(op)] += 1
                    paths[i] = op
                elif op == "submit":
                    calls[k,3] += 1
                elif op == "accepted" and paths[i] != "solve":
                    calls[k,4] += 1
            if not np.array_equal(writes[:,2:7],calls.cumsum(axis=0)):
                raise ValueError("different solver dispatch counters")
    if "source" in z:
        source = z["source"]
        active = np.asarray(result["force_ticket"]) > 0
        if (source.shape != (len(ticks),7) or not np.array_equal(source[:,0],ticks[:,1])
                or not np.array_equal(source[:,5],ticks[:,9]!=0)
                or not np.array_equal(source[:,6],ticks[:,11])
                or not np.array_equal(source[active,4],np.asarray(result["source_ticks"])[active])):
            raise ValueError("different teacher receipt")
    return result


def teacher_ok(z):
    return verify(z)["eligible"]
