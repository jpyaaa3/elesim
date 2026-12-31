"""Optional, offline encoder noise reduction for visual odometry graphs.

Each bend encoder contributes five rotations to camera FK. The same noisy
reading affects both incident edges, so even excellent image registration
can leave a large apparent body rotation. Fit only the measured joint history.
Neither the body trajectory nor a stationary-body decision enters the fit.
"""
from dataclasses import replace

import numpy as np
from scipy.special import chdtri

from .geometry import inverse
from .recording import read_recording
from .tracker import Tracker


_WINDOW = 9
# Upper bounds for trusting a noise estimate from a short, moving sequence:
# 0.5 mm of travel, 1 mrad roll, 0.5 mrad per repeated bend. These bounds
# are never substituted for missing measurements or zero estimated noise.
_SIGMA_CAP = np.array([.0005, .001, .0005, .0005])
# chdtri takes a right-tail probability and returns the chi-square variate.
_RSS_LIMIT = chdtri(_WINDOW - np.arange(1, 4), .01)
if not np.all(np.isfinite(_RSS_LIMIT) & (_RSS_LIMIT > 0.)):
    raise ValueError("invalid wrist regression thresholds")


def _noise(stamps, joints):
    """Estimate encoder noise after removing local quadratic motion."""
    # Third divided differences also cancel quadratics on irregular clocks.
    # Unit-norm coefficients give unit noise gain (uniform dt: Δ³/sqrt(20)).
    t = np.lib.stride_tricks.sliding_window_view(stamps, 4)
    gaps = t[:, :, None] - t[:, None, :]
    coefficients = 1. / np.prod(gaps + np.eye(4), axis=2)
    coefficients /= np.linalg.norm(coefficients, axis=1, keepdims=True)
    samples = np.lib.stride_tricks.sliding_window_view(joints, 4, axis=0)
    residual = np.abs(np.einsum("ij,ikj->ik", coefficients, samples))
    # A reversal can inflate the RMS. Winsorize at three robust sigmas.
    robust = np.median(residual, axis=0) / .6744897501960817
    rms = np.sqrt(np.mean(np.minimum(residual, 3. * robust)**2, axis=0))
    return np.minimum(rms, _SIGMA_CAP)


def _fit_joints(seq, stamps, joints):
    """Use the simplest supported local trend per axis, else the observation."""
    result = joints.copy()
    dt = np.diff(stamps)
    # No interpolation through dropped captures or missing camera support.
    cuts = np.flatnonzero((np.diff(seq) != 1) | (dt > .15)) + 1
    for segment in np.split(np.arange(len(joints)), cuts):
        if len(segment) < _WINDOW:
            continue
        sigma = _noise(stamps[segment], joints[segment])
        for k, index in enumerate(segment):
            first = min(max(0, k - _WINDOW//2), len(segment) - _WINDOW)
            window = segment[first:first + _WINDOW]
            t = stamps[window] - stamps[index]
            basis = np.vander(t / np.max(np.abs(t)), 3, increasing=True)
            y = joints[window]
            pending = sigma > 1e-12
            for order, limit in enumerate(_RSS_LIMIT):
                if not pending.any():
                    break
                design = basis[:, :order+1]
                fit, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
                if rank != order+1:
                    break
                # Approximate 99% chi-square gate for 8, 7 or 6 residual
                # degrees of freedom. Each fit is evaluated at exposure time.
                rss = np.sum((y - design @ fit)**2, axis=0)
                use = pending & (rss <= limit * sigma**2)
                result[index, use] = fit[0, use]
                pending &= ~use
    return result


def _recorded_joints(tracker, directory, digest):
    meta, stream = read_recording(directory)
    if meta["sha256"] != digest or meta["calibration"] != tracker.wrist.digest:
        raise ValueError("recording changed before wrist refinement")
    samples = []
    for frame in stream:  # Consume every frame, including untracked tails, for digest checks.
        i = len(samples)
        if i == len(tracker.seq) or frame.seq != tracker.seq[i]:
            continue
        if (frame.q is None or frame.stamp != tracker.stamps[i]
                or not np.allclose(tracker.wrist(frame.q), tracker.mounts[i], rtol=0., atol=1e-10)):
            raise ValueError("wrist measurement does not match tracked observation")
        samples.append(frame.q)
    if not samples or len(samples) != len(tracker.seq):
        raise ValueError("missing tracked wrist measurement")
    return meta, np.stack(samples)


class _VisualResult(Tracker):
    """Fit visual edges, keeping the measured wrist and raw trajectory for export."""

    def __init__(self, source, meta, mounts):
        super().__init__(source.wrist, meta, source.mode, max_nodes=source.max_nodes,
                         loop_gap=source.loop_gap)
        self.seq, self.stamps, self.timings = source.seq.copy(), source.stamps.copy(), source.timings.copy()
        self.failures, self.loops = source.failures.copy(), source.loops.copy()
        self.recoveries = source.recoveries.copy()
        self.gravity, self.rejected_up = source.gravity.copy(), source.rejected_up
        self.excluded = source.excluded.copy()
        # The fitted joints reduce correlated encoder noise in the graph.
        # Exported cameras and ray origins must still use the exact measured
        # joints at exposure, and raw poses must match the unmodified replay.
        self.raw_poses = source.poses.copy()
        self.mounts = source.mounts.copy()
        self.graph_mounts = mounts
        self.wrist_refinement = dict(method="local-quadratic-edges-v1", sensor_digest=meta["sha256"],
                                     adjusted=sum(not np.array_equal(a, b)
                                                  for a, b in zip(source.mounts, mounts)))
        self.poses, self.edges = source.poses.copy(), source.edges.copy()
        if not self.wrist_refinement["adjusted"]:
            return
        # D_i = F'_i inv(F_i). Preserve the measured optical transformation
        # inv(F_i) Δ_ij F_j for every directed edge, including recovery edges.
        change = [a @ inverse(b) for a, b in zip(mounts, source.mounts)]
        back = list(map(inverse, change))
        self.edges = [replace(edge, delta=change[edge.i] @ edge.delta @ back[edge.j])
                      for edge in source.edges]
        # Change only the initial guess for optimization. Keep the first
        # body exactly fixed so the world frame and gauge stay unchanged.
        anchor = source.poses[0]
        align = anchor @ change[0] @ inverse(anchor)
        self.poses = [anchor.copy()] + [align @ pose @ shift
                                        for pose, shift in zip(source.poses[1:], back[1:])]

    def push(self, frame):
        raise RuntimeError("a refined wrist graph is for export only")


def refine_wrist(tracker, directory, digest):
    """Return a separate final graph for save_result. Leave the live track intact."""
    if tracker.mode not in ("rgbd", "stereo") or isinstance(tracker, _VisualResult):
        raise ValueError("expected an original RGB-D or stereo tracker")
    if tracker._worker is not None:
        raise ValueError("finish live tracking before wrist refinement")
    meta, samples = _recorded_joints(tracker, directory, digest)
    fitted = _fit_joints(tracker.seq, np.asarray(tracker.stamps), samples)
    mounts = []
    for original, q in zip(tracker.mounts, fitted):
        try:
            mounts.append(tracker.wrist(q))
        except ValueError:
            # A fitted polynomial can overshoot a joint limit at an endpoint.
            # Keep the validated measurement instead of clipping a joint.
            mounts.append(original.copy())
    return _VisualResult(tracker, meta, mounts)
