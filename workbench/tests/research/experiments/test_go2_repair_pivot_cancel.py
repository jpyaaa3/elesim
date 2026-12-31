"""Exercise the real Sim Home admission path up to the first physical read."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_repair_pivot_cancel import guard_class
from workbench.research.experiments.go2_repair_pivot_control import gait_class
from workbench.research.experiments.go2_repair_pivot_residual import landing_class


@pytest.fixture
def admission(monkeypatch):
    payload = Path(__file__).resolve().parents[4]/'payload'/'runtime'
    monkeypatch.syspath_prepend(str(payload/'docker'/'sim'/'app'))
    monkeypatch.syspath_prepend(str(payload/'common'/'protocol'))
    from elesim_sim.robot.go2.home_gait import controller
    cls = gait_class(controller.HomeGait,object,None,None,controller.Go2Command)
    guarded = guard_class(cls,controller.Go2Command)

    class HomeOnlyEntry(cls):
        """Replay the old admission policy as a source of entry withdrawals."""
        def drive(self, mpc, arm_home, moving):
            if self.phase == 'entry' and not arm_home:
                self.handoff(mpc, 'arm left Home during entry')
                return False
            return super().drive(mpc, arm_home, moving)

    def enter(segment='p',mode='cw',protected=True,home_only=False):
        factory = guarded if protected else cls
        if home_only:
            factory = guard_class(HomeOnlyEntry, controller.Go2Command)
        gait = factory.__new__(factory)
        gait.clear()
        mpc = SimpleNamespace(locomotion_stage='stand',fault_reason='')
        mpc.set_command = lambda cmd: setattr(mpc,'target',cmd)
        gait.receive(mode,1,segment)
        assert not gait.drive(mpc,True,True)
        assert gait.phase=='entry' and gait.solved_loads is None
        return gait,mpc

    return enter


@pytest.mark.parametrize('mode',['cw','ccw'])
@pytest.mark.parametrize('cause',['changed','arm','expired','solver','sample','stand'])
def test_early_cancel_masks_the_admitted_segment_and_waits_for_neutral(admission,mode,cause):
    gait,mpc = admission(mode=mode, home_only=cause=='arm')
    if cause=='changed':
        gait.receive('brake',2,'new')
    elif cause=='expired':
        gait.packet_age = 50
    elif cause=='solver':
        mpc.fault_reason = 'solver failure'
    elif cause=='sample':
        def invalid():
            raise ValueError('nonfinite gait feedback')
        gait.solved_loads = object()
        gait.sample = invalid
    elif cause=='stand':
        mpc.locomotion_stage = 'walk'
    assert not gait.drive(mpc,cause!='arm',True)
    assert gait.blocked==gait.cancelled_entry=='p'
    assert gait.refusals==1 and gait.tick==0 and gait.reason
    assert mpc.target.yaw_rate==0.
    for i in range(3,8):
        gait.receive(mode,i,'p')
        mpc.target = SimpleNamespace(yaw_rate=-.15)
        assert not gait.drive(mpc,True,True)
        assert mpc.target.yaw_rate==0. and gait.refusals==1
    gait.receive('brake',8,'neutral')
    mpc.fault_reason = 'fault'
    assert not gait.drive(mpc,True,False) and gait.blocked=='p'
    mpc.fault_reason = ''
    mpc.locomotion_stage = 'walk'
    assert not gait.drive(mpc,True,False) and gait.blocked=='p'
    mpc.locomotion_stage = 'stand'
    assert not gait.drive(mpc,True,False) and gait.blocked is None
    gait.receive(mode,9,'p')
    assert not gait.drive(mpc,True,True) and gait.blocked=='p'
    gait.receive('brake',10,'neutral')
    assert not gait.drive(mpc,True,False)
    gait.receive(mode,11,'fresh')
    assert not gait.drive(mpc,True,True)
    assert gait.phase=='entry' and gait.entry_segment=='fresh'


@pytest.mark.parametrize('mode', ['cw', 'ccw'])
def test_current_entry_allows_arm_motion_and_masks_withdrawal_away_from_home(admission, mode):
    gait, mpc = admission(mode=mode)
    assert not gait.drive(mpc, False, True)
    assert gait.phase == 'entry' and gait.blocked is None and gait.refusals == 0
    assert mpc.target.yaw_rate == 0.
    gait.receive('brake', 2, 'neutral')
    assert not gait.drive(mpc, False, False)
    assert gait.blocked == gait.cancelled_entry == 'p'
    assert gait.refusals == 1 and gait.tick == 0 and gait.reason
    assert mpc.target.yaw_rate == 0.


@pytest.mark.parametrize('segment,mode',[('teleop-cw','cw'),('other','forward')])
def test_control_and_nonautomatic_motion_keep_their_own_admission(admission,segment,mode):
    for entry in [admission(segment,mode),admission(protected=False)]:
        gait,mpc = entry
        gait.receive('brake',2,'neutral')
        assert not gait.drive(mpc,True,False)
        assert gait.blocked is None and gait.phase=='mpc'


def test_already_planned_refusal_keeps_pinned_guard(admission):
    gait,mpc = admission()
    gait.pivot_segment = 'p'
    gait.handoff(mpc,'live tripod or body sweep lost before lift')
    assert gait.blocked=='p' and gait.cancelled_entry is None
    assert gait.refusals==1
    gait.receive('brake',2,'neutral')
    assert not gait.drive(mpc,True,False)
    assert gait.blocked is None


def test_foothold_preview_restored_on_motion_change(admission):
    gait,mpc = admission()
    cls = landing_class(type(gait),np.zeros(12),'stride')
    g = cls.__new__(cls)
    g.clear()
    g.phase,g.reason,g.request,g.pivot_segment = 'mpc','stand','brake','pivot'
    g.sample = lambda: SimpleNamespace(pos=np.zeros((1,3)))
    mpc._command_shaper = SimpleNamespace(target=SimpleNamespace(vx=0.,vy=0.,yaw_rate=-.15))
    mpc._walking_recovery = mpc._settling = False
    mpc._contact_gait = SimpleNamespace(blocked=False)
    points = np.full((4,3),.2)
    result = (points,np.zeros((4,2,3)),None)
    reference = mpc._walking_reference = lambda s:s
    preview = mpc._predict_touchdowns = lambda *a,**kw:result
    assert not g.drive(mpc,True,True)
    g.yaw_loop.error = -.032
    args = (None,None,None,None,None,-.15,[0.,.1,.1,0.],.3)
    assert mpc._predict_touchdowns(*args)[0][1,0]>.2
    mpc._contact_gait.blocked = True
    assert mpc._predict_touchdowns(*args) is result
    mpc._command_shaper.target.vx = .1
    assert not g.drive(mpc,True,True)
    assert mpc._walking_reference is reference and mpc._predict_touchdowns is preview
