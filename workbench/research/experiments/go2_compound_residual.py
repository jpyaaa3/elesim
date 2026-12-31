"""On-policy residuals on the frozen Home CTS at 50 Hz.

The caller supplies measured states in the same order as HomeGait.sample,
then writes gait.cts through its ordinary 100 Hz PD and motor limits.  Each
episode owns one lane.  Never pass any solver estimate to this module.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

if __package__:
    from .go2_compound_reward import terminal_reward, tracking_reward
else:
    from go2_compound_reward import terminal_reward, tracking_reward


# CTS consumes leg-major inputs. Sample.q, Sample.dq and gait.cts are joint-major.
LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()
JOINT_ORDER = np.argsort(LEG_ORDER)
STAND_Q = np.array([.1, -.1, .1, -.1, .8, .8, 1., 1., -1.5, -1.5, -1.5, -1.5])
COMMAND_LIMIT = np.array([.08, .035, .08])
CTS_SCALE = np.array([2., 2., .25])
JOINT_LIMIT = .04
JOINT_SLEW = .01
CTS_SHA256 = "3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400"


@dataclass(frozen=True)
class Decision:
    """One vectorized step. Preserve the unsquashed draw for the PPO ratio."""
    obs: np.ndarray
    z: np.ndarray
    logp: np.ndarray
    value: np.ndarray
    command: np.ndarray
    residual: np.ndarray
    version: int
    explored: bool


@dataclass(frozen=True)
class Episode:
    obs: np.ndarray
    z: np.ndarray
    logp: np.ndarray
    value: np.ndarray
    rewards: np.ndarray
    version: int
    bootstrap: float = 0.

    def advantages(self):
        # Each episode ends before another lane or a reset can affect GAE.
        result = np.empty(len(self.rewards), dtype=np.float32)
        carry, v_next = 0., self.bootstrap
        for i in reversed(range(len(result))):
            td = self.rewards[i] + .99*v_next - self.value[i]
            carry = td + .99*.95*carry
            result[i] = carry
            v_next = self.value[i]
        return result


def _stance_drift(rows):
    feet = rows[:, 44:56].reshape(-1, 4, 3)[:, :, :2]
    contact = rows[:, 10:14] > 5.
    starts = contact & ~np.vstack((np.zeros((1, 4), dtype=bool), contact[:-1]))
    origin = np.maximum.accumulate(starts * np.arange(len(rows))[:, None], axis=0)
    distance = np.linalg.norm(feet - feet[origin, np.arange(4)], axis=2)
    return np.where(contact, distance, 0.).max(axis=1)


def episode_from_rows(records, rows, *, n=350, fault=False, home=None, lane=0, bootstrap=None):
    """Join actions at k=0,2,... to post-action samples up to the lane's last tick.

    rows is the unpadded single-lane trial matrix (last row includes the state
    after the final physical tick).  For a collection cut, supply the next
    value estimate as bootstrap.  For a completed run, the fixed stop has no
    trainable actions and its outcome is assigned to the last moving action.
    """
    r = np.asarray(rows, dtype=float)
    if (r.ndim != 2 or r.shape[1] < 59 or len(r) < 2 or n < 2 or n % 2
            or not np.isfinite(r).all() or not np.array_equal(r[:, 0], np.arange(len(r)))):
        raise ValueError("Expected consecutive finite trial rows, starting at tick 0")
    last = min(len(r)-1, n)
    if bootstrap is not None:
        if fault or home is not None or last % 2 or not np.isfinite(bootstrap):
            raise ValueError("Bootstrap only at a non-terminal policy step boundary")
    elif last < n and not fault:
        raise ValueError("A short run needs a fault or a bootstrap estimate")
    elif home is None:
        home = not fault and len(r) >= n+101 and bool(np.all(r[-100:, 9] > 0))
    steps = (last+1)//2
    records = records[:steps]
    if len(records) != steps or any(not d.explored or d.version != records[0].version for d in records):
        raise ValueError("Missing or mixed on-policy draws")
    r = r[:last+1]
    cmd = r[0, 56:59]
    if (np.count_nonzero(cmd[:2]) != 1 or cmd[2] == 0 or
            not np.allclose(r[:-1, 56:59], cmd, rtol=0., atol=1e-7)):
        raise ValueError("The compound reward needs one fixed nonzero axis plus yaw")
    yaw = np.unwrap(np.deg2rad(r[:, 6]))
    a = (yaw[:-1]+yaw[1:])*.5
    dx, dy = np.diff(r[:, 1:3], axis=0).T
    body = np.column_stack((dx*np.cos(a)+dy*np.sin(a), dy*np.cos(a)-dx*np.sin(a), np.diff(yaw)))
    cumulative = np.vstack((np.zeros(3), np.cumsum(body, axis=0)))
    end = np.minimum(2*np.arange(1, steps+1), last)
    start = np.maximum(end-20, 0)
    speed = 100*(cumulative[end]-cumulative[start]) / (end-start)[:, None]
    axis = int(cmd[1] != 0)
    first = np.arange(1, last+1, 2)
    tilt = np.abs(r[:, 4:6]).max(axis=1)
    drift = _stance_drift(r)
    residual = np.stack([d.residual[lane] for d in records])
    change = np.diff(residual, axis=0, prepend=np.zeros_like(residual[:1]))
    reward = tracking_reward(speed[:, axis]/cmd[axis], speed[:, 2]/cmd[2],
                             cross_mps=speed[:, 1-axis], tilt_deg=np.maximum(tilt[first], tilt[end]),
                             stance_drift_m=np.maximum(drift[first], drift[end]),
                             residual_delta_fraction=np.max(np.abs(change), axis=1))
    if bootstrap is None:
        reward[-1] += terminal_reward(home=home, fault=fault, remaining_motion_steps=n//2-steps)
    arrays = [np.stack([getattr(d, name)[lane] for d in records]) for name in ('obs','z','logp','value')]
    return Episode(*arrays, reward.astype(np.float32), records[0].version, float(bootstrap or 0.))


def _network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs,64), nn.ELU(), nn.Linear(64,32), nn.ELU(), nn.Linear(32,outputs))


def _mirror(x):
    return (x.reshape(-1,4,3)[:, [1,0,3,2]] * [-1,1,1]).reshape(x.shape)


class ResidualPPO:
    """CPU actor and critic for the research plant, independent of the frozen CTS."""

    def __init__(self, seed=1215011, branch='command', *, arm=False):
        if branch not in ('command','joint'):
            raise ValueError(branch)
        self.seed, self.branch, self.arm = int(seed), branch, bool(arm)
        self.width = 3 if branch == 'command' else 12
        inputs = 32 + 45 + 2 + 4 + self.width + 8*int(arm)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = _network(inputs, self.width)
            self.critic = _network(inputs, 1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        if arm:
            for net in (self.actor, self.critic):
                nn.init.zeros_(net[0].weight[:, -8:])
        self.log_std = nn.Parameter(torch.full((self.width,), float(np.log(.15))))
        self.params = [*self.actor.parameters(), *self.critic.parameters(), self.log_std]
        self.optimizer = torch.optim.Adam(self.params, lr=3e-4)
        self.generator = torch.Generator().manual_seed(seed)
        self.env_rng = np.random.default_rng(seed)
        self.version = 0
        self.metadata = {}
        self.reset()

    def reset(self, lanes=None, *, gait=None):
        """After gait.clear(), reset all. Partial reset clears the named CTS lanes too."""
        if lanes is None:
            self.latent = self.prev = self.reflected = None
            lanes = slice(None)
        elif gait is None:
            raise ValueError("A partial reset must include its gait")
        elif self.prev is not None:
            self.latent[lanes] = 0
            self.prev[lanes] = 0
            self.reflected[lanes] = False
        if gait is not None:
            gait.frames[lanes] = 0
            gait.action[lanes] = 0
            gait.cts[lanes] = STAND_Q

    @torch.no_grad()
    def predict(self, gait, s, command, *, explore=False, right=False, arm_state=None):
        """Advance one 20 ms step. Mirror only a physically symmetric episode."""
        batch = len(gait.frames)
        u = np.asarray(command, dtype=float).reshape(batch, 3)
        flipped = np.broadcast_to(right,(batch,))
        if self.prev is None:
            self.latent = np.zeros((batch,32),np.float32)
            self.prev = np.zeros((batch,self.width),np.float32)
            self.reflected = np.zeros(batch,bool)
        if self.prev.shape[0] != batch:
            raise ValueError("Call reset() before changing batch size")
        if np.any((self.reflected != flipped) & np.any(gait.frames != 0, axis=(1,2))):
            raise ValueError("Keep reflection fixed within each episode")
        self.reflected[:] = flipped
        if self.arm and flipped.any():
            raise ValueError("Do not implicitly reflect asymmetric arm state")
        frame = np.column_stack((s.omega*.25, s.rot.apply([0.,0.,-1.]), u*CTS_SCALE,
                                 (s.q-STAND_Q)[:, LEG_ORDER], s.dq[:, LEG_ORDER]*.05, gait.action))
        body = s.rot.apply(s.world_velocity)[:, :2]
        loads = np.maximum(s.loads,0.)
        loads = loads/np.maximum(loads.sum(axis=1,keepdims=True),1.)
        if flipped.any():
            frame[flipped, :9] *= [-1,1,-1,1,-1,1,1,-1,-1]
            for start in (9,21,33):
                frame[flipped,start:start+12] = _mirror(frame[flipped,start:start+12])
            loads[flipped] = loads[flipped][:,[1,0,3,2]]
            body[flipped,1] *= -1
        features = [self.latent, frame, body, loads, self.prev]
        if self.arm:
            # Plate extension in m, remaining joints in rad, then their rates.
            arm = np.asarray(arm_state).reshape(batch,8)
            features.append(arm / [.2,1.,1.,1.,.2,1.,1.,1.])
        obs = np.column_stack(features).astype(np.float32)
        if not np.isfinite(obs).all():
            raise ValueError("Invalid residual observation")
        x = torch.from_numpy(obs)
        mean = self.actor(x)
        if explore:
            std = self.log_std.exp()
            z = mean + std*torch.randn(mean.shape, generator=self.generator)
            logp = Normal(mean, std).log_prob(z).sum(1).numpy()
            value = self.critic(x).squeeze(1).numpy()
        else:
            z = mean
            logp = value = np.zeros(batch,np.float32)
        residual = z.tanh().numpy()
        effective = u.copy()
        if self.branch == 'command':
            delta = residual*COMMAND_LIMIT
            delta[flipped, 1:] *= -1
            effective += delta
            frame[:,6:9] = effective*CTS_SCALE
            frame[flipped,7:9] *= -1
        else:
            bound = JOINT_SLEW/JOINT_LIMIT
            residual = np.clip(residual, self.prev-bound, self.prev+bound)

        # History is canonical throughout a reflected episode. Reuse the single
        # CTS encoder result at the next step, never infer twice per tick.
        gait.frames[:,:-1] = gait.frames[:,1:].copy()
        gait.frames[:,-1] = frame
        frames = torch.from_numpy(gait.frames)
        latent = gait.diagonal_actor.student_encoder(frames.flatten(1))
        action = gait.diagonal_actor.actor(torch.cat((latent, frames[:,-1]),dim=1)).numpy()
        if self.branch == 'joint':
            action = action + (JOINT_LIMIT/.25)*residual
        if flipped.any():
            action[flipped] = _mirror(action[flipped])
        if not np.isfinite(action).all() or not np.isfinite(residual).all():
            raise FloatingPointError("Nonfinite action")
        gait.action = action
        gait.cts = STAND_Q + .25*action[:,JOINT_ORDER]
        self.latent = latent.numpy().copy()
        self.prev = residual.copy()
        return Decision(obs, z.numpy(), logp, value, effective, residual, self.version, explore)

    def _snapshot(self):
        return deepcopy(dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                             log_std=self.log_std.detach(), optimizer=self.optimizer.state_dict(),
                             version=self.version, generator=self.generator.get_state()))

    def _restore(self, state):
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        with torch.no_grad():
            self.log_std.copy_(state['log_std'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.version = state['version']
        self.generator.set_state(state['generator'])

    def save(self, path, metadata=None):
        """Atomic episode-boundary save. metadata holds case order and selection results."""
        path = Path(path)
        if metadata is not None:
            self.metadata = metadata
        numpy_rng = np.random.get_state()
        payload = dict(self._snapshot(), seed=self.seed, branch=self.branch, arm=self.arm,
                       metadata=self.metadata, cts_sha256=CTS_SHA256,
                       env_rng=self.env_rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                       python_rng=random.getstate(),
                       numpy_rng=(numpy_rng[0],numpy_rng[1].tolist(),*numpy_rng[2:]))
        tmp = path.with_suffix(path.suffix+'.partial')
        torch.save(payload,tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, *, resume=True):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['cts_sha256'] != CTS_SHA256:
            raise ValueError("Different base CTS model")
        agent = cls(state['seed'],state['branch'],arm=state['arm'])
        agent._restore(state)
        agent.metadata = state['metadata']
        agent.env_rng.bit_generator.state = state['env_rng']
        if resume:
            random.setstate(state['python_rng'])
            np.random.set_state(state['numpy_rng'])
            torch.set_rng_state(state['torch_rng'])
        return agent

    @torch.enable_grad()
    def update(self, episodes):
        episodes = list(episodes)
        if not episodes or any(ep.version != self.version or not len(ep.rewards) for ep in episodes):
            raise ValueError("Empty or stale PPO data")
        def stack(name):
            return torch.as_tensor(np.concatenate([getattr(ep,name) for ep in episodes]),dtype=torch.float32)
        obs, z, logp, old_value = map(stack,('obs','z','logp','value'))
        advantage = torch.from_numpy(np.concatenate([ep.advantages() for ep in episodes]))
        targets = advantage + old_value
        advantage = (advantage-advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
        if not all(t.isfinite().all() for t in (obs,z,logp,advantage,targets)):
            raise ValueError("Nonfinite rollout")
        with torch.no_grad():
            old_mean = self.actor(obs)
            old_std = self.log_std.exp().clone()
            check = Normal(old_mean, old_std).log_prob(z).sum(1)
            max_ratio_error = ((check-logp).exp()-1).abs().max().item()
            if max_ratio_error > 1e-4:
                raise ValueError(f"Rollout policy ratio error {max_ratio_error}")
        state = self._snapshot()
        norm, kl, updates = 0.,0.,0
        try:
            for _ in range(2):
                for idx in torch.randperm(len(obs), generator=self.generator).split(256):
                    policy = Normal(self.actor(obs[idx]), self.log_std.exp())
                    ratio = (policy.log_prob(z[idx]).sum(1)-logp[idx]).exp()
                    a = advantage[idx]
                    loss = -(torch.minimum(a*ratio, a*ratio.clamp(.8,1.2))).mean()
                    loss = loss + .5*nn.functional.mse_loss(self.critic(obs[idx]).squeeze(1),targets[idx])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite PPO objective")
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad = nn.utils.clip_grad_norm_(self.params,.5,error_if_nonfinite=True)
                    self.optimizer.step()
                    updates += 1
                    norm = max(norm,float(grad))
                    with torch.no_grad():
                        # Exact joint Gaussian KL. Both use the same tanh map.
                        new = Normal(self.actor(obs),self.log_std.exp())
                        kl = float(torch.distributions.kl_divergence(Normal(old_mean,old_std),new).sum(1).mean())
                        if not np.isfinite(kl) or not torch.isfinite(self.critic(obs)).all():
                            raise FloatingPointError("Nonfinite PPO output")
                    if kl>.02:
                        break
                if kl>.02:
                    break
        except Exception:
            self._restore(state)
            raise
        self.version += 1
        return dict(version=self.version, steps=len(obs), minibatches=updates, kl=kl,
                    max_ratio_error=max_ratio_error, max_gradient_norm=norm,
                    std=float(self.log_std.detach().exp().mean()), mean_return=float(targets.mean()))
