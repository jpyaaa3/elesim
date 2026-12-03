"""CTS residual shared by the two diagonal support phases of commanded planar translation."""
import numpy as np
import torch
from torch import nn


# Collector format: translation axis (0=x, 1=y), signed speed, unused trim offset.
WALK_CASES = ((0, .80, 0.), (0, -.80, 0.), (1, .35, 0.), (1, -.35, 0.))


class ForwardRhythmActor(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        # CTS order is FL, FR, RL, RR with hip, thigh, calf per leg.
        self.register_buffer('legs', torch.tensor([1, 0, 3, 2]))
        self.register_buffer('joint_sign', torch.tensor([-1., 1., 1.]))
        # Angular velocity is axial. Gravity and planar velocity are polar.
        self.register_buffer('sensor_sign', torch.tensor([-1., 1., -1., 1., -1., 1., 1., -1., -1.]))
        self.residual = nn.Sequential(nn.Linear(225 + 5, 64), nn.ELU(), nn.Linear(64, 12))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def mirror_joints(self, values):
        joints = values.unflatten(-1, (4, 3)).index_select(-2, self.legs)
        return (joints * self.joint_sign).flatten(-2)

    def mirror_history(self, frames):
        parts = [frames[..., :9] * self.sensor_sign]
        parts.extend(self.mirror_joints(chunk) for chunk in frames[..., 9:].split(12, dim=-1))
        return torch.cat(parts, dim=-1)

    def forward(self, frames, task):
        # Original task, moving flag, measured support (-1, 0, +1),
        # signed heading error, FL/FR/RL/RR ground contact.
        mirrored = task[:, 7:8] < 0
        canonical = torch.where(mirrored.unsqueeze(-1), self.mirror_history(frames), frames)
        heading = torch.where(mirrored, -task[:, 8:9], task[:, 8:9])
        feet = task[:, 9:13]
        feet = torch.where(mirrored, feet.index_select(1, self.legs), feet)
        features = torch.cat((canonical.flatten(1), heading, feet), dim=1)
        delta = self.residual(features).tanh()  # at most 0.25 rad per joint
        delta = torch.where(mirrored, self.mirror_joints(delta), delta)
        return self.base(frames, task[:, :6]) + task[:, 6:7] * task[:, 7:8].abs() * delta


class DiagonalSupport:
    """Confirm a support diagonal after three consecutive 100 Hz force samples."""
    def __init__(self, lanes):
        self.side = np.zeros(lanes, dtype=np.int8)
        self.candidate = self.side.copy()
        self.count = np.zeros(lanes, dtype=int)

    def observe(self, loads):
        fl, fr, rl, rr = (loads > 1.).T
        candidate = (fl & rr).astype(np.int8) - (fr & rl).astype(np.int8)
        self.count = np.where(candidate == self.candidate, self.count + 1, 1)
        self.candidate = candidate
        confirmed = (candidate != 0) & (self.count >= 3)
        self.side[confirmed] = candidate[confirmed]
        return self.side


def contact_context(moving, support, heading_error, loads):
    return np.column_stack((np.full(len(support), moving), support,
                            heading_error, loads > 1.)).astype(np.float32)


def support_at_stop(loads):
    """100 Hz samples through the last moving step, including the initial and final gaps."""
    tracker = DiagonalSupport(loads.shape[1])
    sides = np.stack([tracker.observe(sample).copy() for sample in loads])
    names = {1: 'FL_RR', -1: 'FR_RL', 0: 'unconfirmed'}
    rows = []
    for lane, series in enumerate(sides.T):
        # The first stable support is acquisition, not a change of diagonal.
        transfers = np.flatnonzero((series[1:] != series[:-1]) & (series[:-1] != 0)) + 2
        gaps = np.diff(np.r_[0, transfers, len(series)])
        current = tracker.candidate[lane] if tracker.count[lane] >= 3 else 0
        rows.append(dict(longest_no_transfer_s=float(gaps.max()) / 100,
                         transfer_count=len(transfers),
                         stop_support=names[current], last_stable_support=names[series[-1]],
                         stop_loaded_feet=[foot for foot, load in zip(('FL','FR','RL','RR'), loads[-1,lane])
                                           if load > 1.]))
    return rows


def walking_terms(data):
    """Positive credit only for a completed transfer with progress; slip is independent."""
    m = int(data['motion'])
    state, loads = data['state'][:m+1], data['loads'][:2*m]
    feet = data['feet'][:2*m]
    stance = loads > 1.
    # Count horizontal slip only between consecutive loaded samples of the same foot.
    sliding = np.linalg.norm(np.diff(feet, axis=0), axis=-1) * (stance[1:] & stance[:-1])
    slip = np.zeros((2*m, state.shape[1]))
    slip[1:] = sliding.sum(axis=-1) / np.maximum((stance[1:] & stance[:-1]).sum(axis=-1), 1)
    slip = slip.reshape(m, 2, -1).sum(axis=1)  # metres per tick
    tracker = DiagonalSupport(state.shape[1])
    sides = np.stack([tracker.observe(sample).copy() for sample in loads])
    coordination = np.zeros_like(slip)
    events = []
    for lane, (axis, speed, _) in enumerate(data['cases']):
        w, x, y, z = state[:, lane, 3:7].T
        yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
        c, s = np.cos(yaw[0]), np.sin(yaw[0])
        xy = state[:, lane, :2] @ np.array([[c, -s], [s, c]])
        changes = np.flatnonzero(np.diff(sides[:, lane], prepend=0))
        for start, end in zip(changes, changes[1:]):
            t0, t1 = start//2+1, end//2+1
            dt = .02*(t1-t0)
            dx, dy = xy[t1]-xy[t0]
            progress = np.sign(speed)*(dx,dy)[int(axis)]
            events.append(dict(lane=lane, from_support=int(sides[start,lane]),
                               support=int(sides[end,lane]), end_tick=int(t1), duration_s=dt,
                               progress_m=float(progress), cross_m=float((dy,dx)[int(axis)]),
                               forward_m=float(dx), side_m=float(dy), yaw_rad=float(yaw[t1]-yaw[t0])))
            # Fraction of samples with both diagonals coordinated (one in stance,
            # the other in swing). Three/four-foot transitions earn no bonus.
            fl,fr,rl,rr = stance[start:end,lane].T
            coordinated = (fl == rr) & (fr == rl) & (fl != fr)
            target = abs(speed)*dt
            pace = np.exp(-((progress-target)/(.25*target))**2) if progress > 0 else 0.
            coordination[t1-1,lane] = coordinated.sum()/(2*m)*pace
    return slip, coordination, events


STEP_FIELDS = ('duration_s', 'progress_m', 'cross_m', 'yaw_rad')


def step_predictions(reference, actual, lane):
    """Use only independent calibration steps, conditioned on the current support."""
    result = {}
    for side, name in ((1, 'FL_RR'), (-1, 'FR_RL')):
        fit = [s for s in reference if s['from_support'] == side]
        test = [s for s in actual if s['lane'] == lane and s['from_support'] == side]
        metrics = dict(calibration_count=len(fit), test_count=len(test))
        for field in STEP_FIELDS:
            pred = float(np.median([s[field] for s in fit])) if fit else None
            metrics[field+'_prediction'] = pred
            metrics[field+'_p95_error'] = (float(np.percentile([abs(s[field]-pred) for s in test], 95))
                                           if fit and test else None)
        result[name] = metrics
    return result
