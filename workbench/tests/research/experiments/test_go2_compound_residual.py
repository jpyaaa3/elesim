"""Validate learned residuals independently from the GPU-only simulator."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip("torch")

from workbench.research.experiments.go2_compound_residual import (
    CTS_SHA256, JOINT_ORDER, LEG_ORDER, STAND_Q, ResidualPPO, episode_from_rows,
)


@pytest.fixture(scope="module")
def cts():
    path = Path(__file__).resolve().parents[4] / (
        'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/diagonal_cts.pt')
    assert sha256(path.read_bytes()).hexdigest() == CTS_SHA256
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch.jit.load(str(path), map_location='cpu').eval()
    finally:
        torch.set_num_threads(threads)


def plant(model, count=1):
    return SimpleNamespace(frames=np.zeros((count,5,45),np.float32), action=np.zeros((count,12)),
                           cts=np.tile(STAND_Q,(count,1)),diagonal_actor=model)


def sample(count=1):
    return SimpleNamespace(
        q=np.tile(STAND_Q + np.linspace(-.08,.12,12),(count,1)),
        dq=np.tile(np.arange(12)*.1,(count,1)),
        omega=np.tile([.2,.4,-.65],(count,1)),
        loads=np.tile([-1.,38.,26.,0.],(count,1)),
        world_velocity=np.tile([.4,.1,.0],(count,1)),
        rot=Rotation.from_euler('z',np.full(count,.1)),
    )


def trace(n=6, *, reverse=False):
    r = np.zeros((n+101,59))
    r[:,0] = np.arange(len(r))
    r[:n,56:59] = [-.8,0,-.8 if reverse else .8]
    angle = np.pi-.02 + np.minimum(r[:,0],n)*.008
    r[:,6] = (np.rad2deg(angle)+180)%360-180
    mid = (angle[:n]+angle[1:n+1])*.5
    r[1:n+1,1:3] = np.cumsum(-.008*np.column_stack((np.cos(mid),np.sin(mid))),axis=0)
    r[n+1:,9] = 1.
    r[:,10:14] = 10.
    return r


@pytest.mark.parametrize("branch",["command","joint"])
def test_zero_update_matches_export_and_partial_reset(cts,branch):
    p, g, s = ResidualPPO(branch=branch), plant(cts,2), sample(2)
    cmd = np.tile([-.8,0.,.8],(2,1))
    cts.reset()
    previous = np.zeros(12)
    for k in range(8):
        frame = np.r_[s.omega[0]*.25, s.rot.apply([0.,0.,-1.])[0], [-1.6,0.,.2],
                      (s.q[0]-STAND_Q)[LEG_ORDER],s.dq[0,LEG_ORDER]*.05,previous]
        with torch.no_grad():
            previous = cts(torch.tensor(frame[None],dtype=torch.float32)).numpy()[0]
        if k == 5:
            p.reset([1],gait=g)
        decision = p.predict(g,s,cmd)
        np.testing.assert_allclose(g.action[0], previous,atol=1e-5)
        np.testing.assert_allclose(g.cts[0], STAND_Q + .25*previous[JOINT_ORDER],atol=1e-5)
        assert decision.obs.shape == (2,86 if branch=='command' else 95)
        np.testing.assert_allclose(decision.obs[:,79:83],np.tile([0,38/64,26/64,0],(2,1)))
        np.testing.assert_array_equal(decision.command,cmd)
        if k==5:
            np.testing.assert_array_equal(g.frames[1,:-1],0)
            np.testing.assert_array_equal(decision.obs[1,:32],0)
            assert np.any(g.frames[0,:-1])
            assert np.any(decision.obs[0,:32])


def test_right_episode_and_arm_guard(cts):
    g, s, p = plant(cts),sample(),ResidualPPO()
    d = p.predict(g,s,[[.8,.2,-.8]],right=True)
    np.testing.assert_allclose(d.obs[0,38:41],[1.6,-.4,.2])
    np.testing.assert_allclose(d.obs[0,79:83],[38/64,0,0,26/64])
    np.testing.assert_allclose(d.obs[0,32:35],[-.05,.1,.1625])
    with pytest.raises(ValueError):
        p.predict(g,s,[[.8,.2,-.8]],right=False)
    p = ResidualPPO(arm=True)
    g = plant(cts)
    with pytest.raises(ValueError):
        p.predict(g,s,[[.8,.2,-.8]],right=True,arm_state=np.zeros((1,8)))
    p.reset()
    d = p.predict(g,s,[[.8,.2,-.8]],arm_state=np.ones((1,8)))
    assert d.obs.shape == (1,94)
    np.testing.assert_array_equal(d.obs[0,-8:],[5,1,1,1,5,1,1,1])


def test_joint_slew(cts):
    g,s,p = plant(cts),sample(),ResidualPPO(branch='joint')
    with torch.no_grad():
        p.actor[-1].bias.fill_(10.)
    for fraction in (.25,.5,.75,1.,1.):
        d = p.predict(g,s,[.8,0,.8])
        np.testing.assert_allclose(d.residual,fraction,atol=1e-5)
        with torch.no_grad():
            h = torch.from_numpy(g.frames)
            latent = cts.student_encoder(h.flatten(1))
            ref = cts.actor(torch.cat((latent,h[:,-1]),1)).numpy()
        np.testing.assert_allclose(g.cts - STAND_Q - .25*ref[:,JOINT_ORDER],fraction*.04,atol=1e-6)


def rollout(p,cts,n=6):
    p.reset()
    g,s = plant(cts,2),sample(2)
    return [p.predict(g,s,np.tile([-.8,0,.8],(2,1)),explore=True) for _ in range(n//2)]


def test_episode_alignment_and_masks(cts):
    p = ResidualPPO()
    rows = trace()
    records = [replace(d,residual=np.zeros_like(d.residual)) for d in rollout(p,cts)]
    good = episode_from_rows(records,rows,n=6,lane=0)
    np.testing.assert_allclose(good.rewards,[1,1,11],atol=1e-6)
    bad = episode_from_rows(records,rows[:4],n=6,lane=1,fault=True)
    np.testing.assert_allclose(bad.rewards,[1,-11],atol=1e-6)
    assert bad.bootstrap == 0
    assert len(bad.obs)==2
    np.testing.assert_array_equal(bad.z[0],records[0].z[1])
    wrong = episode_from_rows(records,trace(reverse=True),n=6,home=False)
    np.testing.assert_allclose(wrong.rewards,[-.2,-.2,-10.2],atol=1e-6)
    cut = episode_from_rows(records,rows[:3],n=6,bootstrap=5.)
    assert cut.advantages()[0] == pytest.approx(1+.99*5-cut.value[0])
    with pytest.raises(ValueError):
        episode_from_rows(records,rows[:3],n=6)
    rows[2,44] = .02
    rows[3,10] = 0.
    slipped = episode_from_rows(records,rows,n=6)
    np.testing.assert_allclose(slipped.rewards,[.7,1,11],atol=1e-6)


def test_resume_reproduces_update_and_keeps_cts_frozen(cts,tmp_path):
    p = ResidualPPO()
    def collect(p):
        draws = rollout(p,cts,260)
        return [episode_from_rows(draws,trace(260),n=260),
                episode_from_rows(draws,trace(260)[:260],n=260,fault=True,lane=1)]
    weights = {k:v.detach().clone() for k,v in cts.state_dict().items()}
    with torch.no_grad():
        ep = collect(p)
        metrics = p.update(ep)
    assert metrics['steps'] == 260
    assert metrics['max_ratio_error'] < 1e-4
    assert np.isfinite(metrics['max_gradient_norm'])
    assert metrics['minibatches'] >= 2
    with pytest.raises(ValueError):
        p.update(ep)
    path = tmp_path/'one.pt'
    p.save(path,metadata={'order':['WQ','SE']})
    resumed = ResidualPPO.load(path)
    assert resumed.metadata == {'order':['WQ','SE']}
    assert p.env_rng.random() == resumed.env_rng.random()
    for left,right in zip(p.params,resumed.params):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    assert p.update(collect(p)) == resumed.update(collect(resumed))
    for key, value in cts.state_dict().items():
        torch.testing.assert_close(weights[key],value,rtol=0,atol=0)


def test_batch_shapes_boot_to_stop_and_fault_mask(cts, tmp_path):
    from workbench.research.experiments import go2_compound_batch as batch
    path = Path(__file__).resolve().parents[4] / (
        'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz')
    with np.load(path) as f:
        ref = dict(f)
    b = batch.B
    packet = np.zeros((b,69))
    packet[:,2] = ref['body'][2]
    packet[:,3:7] = Rotation.from_euler('xyz',ref['rpy']).as_quat()[[3,0,1,2]]
    packet[:,13:25] = ref['joints']
    feet = Rotation.from_euler('xyz',ref['rpy']).apply(ref['feet'])+[.002,0,ref['body'][2]]
    packet[:,37:49] = feet.ravel()
    packet[:,49:65:4] = 1
    packet[:,65:69] = 35
    state = batch.packed_state(packet)
    assert batch.measured_stand(state,ref).all()
    packet[0,66] = 0
    assert batch.measured_stand(batch.packed_state(packet),ref).sum()==b-1

    class Replay(batch.Plant):
        def __init__(self):
            self.ref = ref
            self.attempts = []
            self.gait = plant(cts,b)
            self.robot = SimpleNamespace(control_dofs_force=self.force)
            self.scene = SimpleNamespace(step=lambda:None)
            self.indices = LEG_ORDER.tolist()

        def reset(self,scale):
            self.mu = np.full(4,.8*scale)
            self.arm0 = np.zeros((b,14))
            self.count = 0
            self.stops = 0

        def capture(self):
            return None

        def prescribe(self):
            pass

        def sample(self,loads):
            v = batch.packed_state(packet.copy())
            if self.count==3:
                v.pos[0,2] = .12
            return v

        def force(self,tau,dofs_idx_local):
            assert tau.shape==(b,12)
            if self.count>=3:
                np.testing.assert_array_equal(tau[0],0)
            self.count += 1

        def stop_predict(self,gait,s,u,right):
            np.testing.assert_array_equal(u,0)
            self.stops += 1

    env = Replay()
    p = ResidualPPO()
    with torch.no_grad():
        batch.train(env,p,tmp_path,end=1)
    assert env.stops==110
    report = p.metadata['updates'][0]
    assert report['update']['steps']==2*(7*175+2)
    assert len(report['train'])==16
    assert report['train'][0]['fault']
    assert report['train'][0]['linear'] is None
    assert report['train'][1]['home']
    assert not report['train'][1]['passed']
    assert report['train'][1]['linear']==0.
    assert ResidualPPO.load(tmp_path/'latest.pt').metadata==p.metadata
