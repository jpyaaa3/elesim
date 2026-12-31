"""Public A eligibility, with the trial's real Audit wrapping a synthetic solver."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_compound_trial import Audit
from workbench.research.experiments.go2_gen2_teacher_audit import TeacherAudit, teacher_ok, verify


class Device:
    def __init__(self):
        self.waits = self.reads = 0
        self.status = 0

    def dispatch_control(self,sample):
        value = self.reads+1
        def finish():
            self.reads += 1
            if self.status == -1:
                raise ValueError("device failed")
            return np.full((4,3),float(value)),None,None,self.status
        def wait():
            self.waits += 1
        return finish,wait


class Solver:
    def __init__(self):
        self._solver = Device()

    def reset(self):
        pass

    def solve(self,sample):
        finish,_ = self._solver.dispatch_control(sample)
        return finish()[0]

    def dispatch_measured(self,sample):
        finish,_ = self._solver.dispatch_control(sample)
        return lambda:finish()[0]

    def prepare_prediction(self,sample):
        finish,wait = self._solver.dispatch_control(sample)
        return (lambda:finish()[0]),wait


class Controller:
    def __init__(self):
        self.robot = SimpleNamespace(control_dofs_position=lambda *a,**kw:None,
                                     control_dofs_force=lambda *a,**kw:None)
        self._solver = Solver()
        self._force_requested = np.zeros((4,3))
        self._forces = self._force_requested.copy()
        self._tau_hold = np.zeros(12)
        self._step_i = 0
        self._brake_force_pending = self._faulted = self._settling = False
        self._prediction = None
        self.lookahead_counts = dict(applied=0)
        self.contact = np.ones((4,12))

    def _force_solve_due(self,contacts):
        return self.due

    def step(self,action):
        sample = SimpleNamespace(contacts=self.contact)
        if action in ("reset","drop"):
            self._prediction = None
            if action == "reset":
                self._solver.reset()
        self.due = action not in ("hold","predict","stand")
        if action == "stand":
            self.robot.control_dofs_position(np.zeros(12),dofs_idx_local=range(12))
            return
        self._torques(sample,action)
        self.robot.control_dofs_force(self._tau_hold,dofs_idx_local=range(12))
        self._step_i += 1

    def _torques(self,sample,action):
        if action == "predict":
            receive,wait = self._solver.prepare_prediction(sample)
            self._prediction = SimpleNamespace(receive=receive,wait=wait)
            wait()
        elif action == "use":
            self._force_requested = self._prediction.receive()
            self._prediction = None
            self.lookahead_counts["applied"] += 1
        elif action == "solve":
            self._force_requested = self._solver.solve(sample)
        elif action == "failed":
            receive = self._solver.dispatch_measured(sample)
            try:
                receive()
            except ValueError:
                self._faulted = True
        elif action not in ("hold","unconfirmed"):
            self._force_requested = self._solver.dispatch_measured(sample)()
        self._forces = self._force_requested.copy()
        self._tau_hold = self._forces.ravel()


class Run:
    def __init__(self):
        c = self.controller = Controller()
        self.audit = Audit(c.robot,range(12),c)
        self.teacher = TeacherAudit(c)
        self.reset()

    def reset(self):
        self.teacher.reset()
        self.audit.reset()
        self.controller._solver.reset()
        self.controller.step("stand")
        self.source,self.writes = [],[]

    def drive(self,*actions):
        for action in actions:
            k = len(self.source)
            self.audit.begin(k)
            self.teacher.begin(k)
            self.controller.step(action)
            self.teacher.record(self.audit)
            self.source.append(self.audit.record())
            self.writes.append(np.r_[self.audit.writes,self.audit.kind=="position",
                                      list(self.audit.counts.values()),self.audit.output])
        return dict(self.teacher.export(),write=np.asarray(self.writes),source=np.asarray(self.source))


def test_actual_dispatch_wait_accept_and_held_sources():
    run = Run()
    data = run.drive("stand","solve","hold","measured","predict","use","stand")
    report = verify(data)
    assert report["eligible"] and report["fresh_ticks"] == [1,3,5]
    assert report["source_ticks"] == [-1,1,1,3,3,4,-1]
    assert report["force_ticket"] == [0,1,1,2,2,3,0]
    assert report["counts"]["submit"] == 3
    assert report["counts"]["wait"] == 1 and report["counts"]["device"] == 3
    assert run.controller._solver._solver.reads == 3
    run.reset()
    assert verify(run.drive("measured"))["source_ticks"] == [0]


@pytest.mark.parametrize("action",["reset","drop"])
def test_invalidated_prediction_is_never_fetched(action):
    run = Run()
    result = verify(run.drive("measured","predict",action))
    assert result["eligible"] and result["discarded"] == [2]
    assert result["source_ticks"] == [0,0,2]
    assert run.controller._solver._solver.waits == 1
    assert run.controller._solver._solver.reads == 2
    assert result["counts"]["reset"] == 1+int(action=="reset")


def test_wait_does_not_commit_and_snapshot_does_not_drain_queue():
    run = Run()
    data = run.drive("measured","predict")
    result = verify(data)
    assert result["outstanding"] == [2] and not result["eligible"]
    assert run.controller._solver._solver.reads == 1
    assert teacher_ok(run.drive("use"))


def test_unconfirmed_force_preserved_as_diagnostic_without_promoting_it():
    run = Run()
    data = run.drive("unconfirmed","hold","measured")
    result = verify(data)
    assert not result["eligible"] and result["unconfirmed_force_ticks"] == [0,1]
    assert result["source_ticks"] == [-1,-1,2] and result["fresh_ticks"] == [2]


def test_old_force_cannot_cross_a_support_change():
    run = Run()
    run.drive("measured")
    run.controller.contact[0] = 0.
    assert verify(run.drive("hold"))["unconfirmed_force_ticks"] == [1]


@pytest.mark.parametrize("field",["_walking_recovery","_stand_recovery","_brake_step"])
def test_recovery_not_counted_as_teacher(field):
    run = Run()
    setattr(run.controller,field,True)
    result = verify(run.drive("measured"))
    assert not result["eligible"] and result["recovery_ticks"] == [0]


def test_fault_and_device_exception_retain_their_ticket():
    run = Run()
    run.controller._solver._solver.status = -1
    data = run.drive("failed")
    result = verify(data)
    assert not result["eligible"] and result["fallback_ticks"] == result["fault_ticks"] == [0]
    assert any(e["op"]=="error" and e["ticket"]==1 for e in json.loads(data["teacher_events"]))


def test_leg_write_bypassing_mppi_cannot_be_a_teacher_even_if_it_is_standing():
    run = Run()
    run.drive("measured")
    run.audit.begin(1)
    run.teacher.begin(1)
    run.controller.robot.control_dofs_position(np.zeros(12),dofs_idx_local=range(12))
    run.teacher.record(run.audit)
    result = verify(run.teacher.export())
    assert not result["eligible"] and result["fallback_ticks"] == [1]


def test_separate_trial_audit_counters_cannot_be_substituted():
    data = Run().drive("measured","predict","use")
    data["write"][1,5] -= 1
    with pytest.raises(ValueError,match="dispatch counters"):
        verify(data)


@pytest.mark.parametrize("key",["write","source","teacher_force","teacher_events","teacher_audit"])
def test_reject_mismatched_evidence(key):
    data = Run().drive("measured","predict","use")
    if key == "write":
        data[key][0,-1] += .1
    elif key == "source":
        data[key][2,4] = 2
    elif key == "teacher_force":
        data[key][0,0,0,0] += 1.
    elif key == "teacher_events":
        data[key] = json.dumps([x for x in json.loads(data[key]) if x["op"]!="wait"])
    else:
        data[key] = "{}"
    with pytest.raises(ValueError):
        verify(data)
