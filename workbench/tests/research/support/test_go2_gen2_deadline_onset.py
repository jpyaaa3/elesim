"""Early command changes must preserve both clocks, all controls and the deadline."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_onset as onset


def records(release=8,power=4.5,delay=0,leg=0,command=(.8,0.,.8),late=False,
            restart=None,free=False):
    x=np.arange(25)
    schedule=(1.-np.clip((x-delay)/(24-delay),0.,1.))**power
    sample=NS(loads=np.zeros((1,4)))
    brake=NS(departing=None,ramp_factor=lambda i:schedule[i])
    ctrl=onset.Onset()
    n=45
    f=np.zeros((n,52))
    phase=[]
    log=np.empty((n,3))
    for k in range(n):
        j=k-release
        if j<0 or restart is not None and j>=restart:
            j=-1
        sample.loads.fill(0.)
        if not late or j>=5:
            sample.loads[0,leg]=105.
            sample.loads[0,3-leg]=75.
            if free:
                sample.loads[0,2+leg]=7.
        f[k,12:16]=sample.loads[0]
        phase.append("walk" if j<0 else "decel" if j<24 else "hold")
        last=np.asarray(command)
        value=last if j<0 else last*schedule[min(j,24)]
        log[k]=ctrl.apply(k,j,k%2==0 and j<24,brake,sample,last,value)
    return dict(robust_feedback=f,robust_phase=np.array(phase),trace=log,cts_load_ramp=np.stack(ctrl.rows))


def check(z):
    onset.verify(dict(scene=2,split="screen"),z,("onset-flat",set(range(16))))


@pytest.mark.parametrize("leg,turn",[(0,.8),(1,-.8)])
@pytest.mark.parametrize("release,delay",[(8,0),(8,2),(9,3)])
def test_both_axes_and_both_clocks(leg,turn,release,delay):
    z=records(release=release,delay=delay,leg=leg,command=(.8,0.,turn))
    check(z)
    m=z["cts_load_ramp"]
    k=int(np.flatnonzero(m[:,3]>=0.)[0])
    assert k%2==0 and k>release+delay
    assert m[k,7]>m[k,4]
    np.testing.assert_array_equal(m[:k,4:7],m[:k,7:10])
    np.testing.assert_array_equal(m[release+24:,4:10],0.)
    for stride in (1,2):
        old=m[k-stride:release+25:stride,4:7]
        new=m[k-stride:release+25:stride,7:10]
        np.testing.assert_allclose(old.sum(axis=0),new.sum(axis=0),atol=1.e-9)
        assert np.max(-np.diff(new[:,0]))<=np.max(-np.diff(old[:,0]))+1.e-9
        assert np.all(np.diff(np.abs(new),axis=0)<=1.e-9)


@pytest.mark.parametrize("options",[dict(command=(.8,.35,0.)),dict(command=(.8,0.,0.)),
                                     dict(command=(-.8,0.,.8)),dict(late=True),dict(free=True),
                                     dict(power=1.),dict(release=9,delay=0)])
def test_no_action_on_nonturn_no_diagonal_or_late_opportunity(options):
    z=records(**options)
    check(z)
    assert np.all(z["cts_load_ramp"][:,3]==-1.)


def test_restart_drops_plan_and_corrupted_command_is_not_accepted():
    z=records(restart=12)
    check(z)
    np.testing.assert_array_equal(z["cts_load_ramp"][20:,3],-1.)
    z["cts_load_ramp"][20,7]=0.
    z["trace"][20,0]=0.
    with pytest.raises(ValueError):
        check(z)


def test_first_tick_and_trigger_are_audited():
    z=records()
    z["robust_feedback"][9,12:16]=0.
    with pytest.raises(ValueError,match="trigger"):
        check(z)
    z=records()
    z["cts_load_ramp"][15,7]+=.003
    z["trace"][15,0]+=.003
    with pytest.raises(ValueError,match="shape"):
        check(z)


def test_symmetric_two_input_attribution():
    from workbench.research.analysis.go2_gen2_deadline_calf_inputs import attribute
    x,y,rest=attribute(2.,5.,9.,8.,15.)
    np.testing.assert_allclose((x,y,rest),(5.5,4.5,3.))
