"""Anchored SE(3) optimization of chronologically indexed body keyframes."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from ..vision.floor_calibration import camera_transform
from .gravity import direction


_TILT_SIGMA = .015


@dataclass(frozen=True)
class Edge:
    """Measured inv(T_MBi) @ T_MBj, with isotropic metre and radian errors."""

    i: int
    j: int
    delta: np.ndarray
    translation_sigma: float = .025
    rotation_sigma: float = .015
    loop: bool = False
    residual_weight: float = 1.

    def __post_init__(self):
        if (not all(isinstance(i, Integral) and not isinstance(i, bool) and i >= 0
                    for i in (self.i, self.j)) or self.i == self.j):
            raise ValueError("expected distinct nonnegative pose indices")
        # Reverse edges are valid. Subtracting unsigned recording IDs directly
        # would wrap the temporal span used by the loop gate.
        object.__setattr__(self, "i", int(self.i))
        object.__setattr__(self, "j", int(self.j))
        for sigma in (self.translation_sigma, self.rotation_sigma):
            if (isinstance(sigma, bool) or not isinstance(sigma, Real)
                    or not np.isfinite(sigma) or sigma <= 0):
                raise ValueError("invalid edge uncertainty")
        if not isinstance(self.loop, (bool, np.bool_)):
            raise ValueError("invalid loop flag")
        if (isinstance(self.residual_weight, bool) or not isinstance(self.residual_weight, Real)
                or not 0. < self.residual_weight <= 1. or (not self.loop and self.residual_weight != 1.)):
            raise ValueError("invalid loop residual weight")
        delta = camera_transform(self.delta)
        delta.setflags(write=False)
        object.__setattr__(self, "delta", delta)


def _errors(poses, i, j, delta):
    """Log(inv(delta) @ inv(poses[i]) @ poses[j]), translation then rotation."""
    rotation = poses[i, :3, :3]
    predicted = (rotation @ delta[:, :3, :3]).transpose(0, 2, 1)
    offset = poses[j, :3, 3] - poses[i, :3, 3] - (rotation @ delta[:, :3, 3:])[:, :, 0]
    t = (predicted @ offset[:, :, None])[:, :, 0]
    phi = Rotation.from_matrix(predicted @ poses[j, :3, :3]).as_rotvec()
    # Inverse SO(3) left Jacobian acting on t, including the small-angle limit.
    theta = np.linalg.norm(phi, axis=1)
    c = np.full_like(theta, 1 / 12)
    a = theta[theta > 1e-4]
    c[theta > 1e-4] = (1 - .5 * a / np.tan(.5 * a)) / a**2
    cross = np.cross(phi, t)
    return np.column_stack((t - .5 * cross + c[:, None] * np.cross(phi, cross), phi))


def _accepted(poses, edges):
    """Veto gross loop inconsistencies before they can pull the graph around."""
    if any(not isinstance(e, Edge) or max(e.i, e.j) >= len(poses) for e in edges):
        raise ValueError("invalid graph edge or pose index")
    regular = [e for e in edges if not e.loop]
    loops = [e for e in edges if e.loop]
    if not loops:
        return regular
    # Independent odometry error grows roughly as sqrt(keyframe span). Use
    # typical per-step variance to tolerate accumulated drift, not a fixed
    # distance. A six-sigma cutoff only excludes gross inconsistencies.
    variance = np.zeros(2)
    if regular:
        variance = np.median([[e.translation_sigma**2 / abs(e.j - e.i),
                               e.rotation_sigma**2 / abs(e.j - e.i)] for e in regular], axis=0)
    residual = _errors(poses, [e.i for e in loops], [e.j for e in loops],
                       np.stack([e.delta for e in loops]))
    for e, r in zip(loops, residual):
        total = variance * abs(e.j - e.i) + np.square([e.translation_sigma, e.rotation_sigma])
        if np.dot(r[:3], r[:3]) / total[0] + np.dot(r[3:], r[3:]) / total[1] <= 6**2:
            regular.append(e)
    return regular


def optimize_poses(poses, edges, *, gravity=None) -> np.ndarray:
    """Return corrected T_MB poses. The first pose defines the map gauge.

    The input poses must be a locally continuous odometry estimate. Candidate
    loops must already have passed sensor registration and overlap checks.
    """
    return optimize_poses_with_loops(poses, edges, gravity=gravity)[0]


def optimize_poses_with_loops(poses, edges, *, gravity=None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return optimized poses and the directed loop node pairs used in that solve."""
    initial = np.stack([camera_transform(p) for p in poses])
    accepted = _accepted(initial, tuple(edges))
    result = _solve(initial, accepted, gravity)
    return result, [(e.i, e.j) for e in accepted if e.loop]


def _tilt_weight(predicted, measured, pairs):
    """Estimate relative tilt precision from disagreement of paired increments.

    Write successive differences as x = motion + registration error and
    y = motion + change in gravity noise. If the two errors are independent
    of each other and of motion, cov(x-y, x) and cov(y-x, y) isolate their
    variances. Two gravity readings contribute noise to each increment.
    """
    x = np.diff(predicted, axis=0)[pairs]
    y = np.diff(measured, axis=0)[pairs]
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    registration = np.sum((x-y) * x)
    gravity = np.sum((y-x) * y) / 2
    if registration <= 0.:
        return 0.
    if registration >= gravity:
        return 1.
    return np.sqrt(registration / gravity)


def _gravity_constraints(initial, gravity):
    """Estimate a common up direction without rotating the anchored map.

    The first available gravity sample establishes the live map frame. Its
    noise must not become a relative rotation between that pose and every
    later node. Use the measured orientation at each node to transport up
    into the *same* map, including the fixed node in the consensus.
    """
    indices = np.array(sorted(gravity), dtype=np.intp)
    up = np.array([direction(gravity[k]) for k in indices])
    if len(indices) < 2:
        return None
    mapped = (initial[indices, :3, :3] @ up[..., None])[..., 0]
    reference = mapped.mean(axis=0)
    length = np.linalg.norm(reference)
    if length < 1e-8:
        return None
    reference /= length
    # Bounded Cauchy reweighting on unit-vector chords is equivariant to a
    # change of map axes. A component-wise median would depend on heading.
    scale = 3 * _TILT_SIGMA
    for _ in range(8):
        weights = 1 / (1 + np.sum((mapped-reference)**2, axis=1) / scale**2)
        center = weights @ mapped
        length = np.linalg.norm(center)
        if length < 1e-8:
            return None
        center /= length
        if np.linalg.norm(center-reference) < 1e-9:
            reference = center
            break
        reference = center
    # Require agreement from a majority within the tracker's own admissible
    # cone. The fixed node cannot move, so its residual would be constant.
    supported = mapped @ reference >= np.cos(np.deg2rad(12.))
    if np.count_nonzero(supported) <= len(indices) // 2:
        return None
    if not supported.all():
        reference = weights[supported] @ mapped[supported]
        reference /= np.linalg.norm(reference)
    # Adjacent directions in map coordinates have had the observed body
    # rotation removed. For independent isotropic tangent noise their chord
    # differences have median 2*sqrt(log(2))*sigma. Limit false corrections
    # across the whole set with a Bonferroni radial band. Never bridge gaps.
    pairs = supported[1:] & supported[:-1] & (np.diff(indices) == 1)
    band = 0.
    weight = 0.
    if np.count_nonzero(pairs) >= 6:
        changes = np.linalg.norm(np.diff(mapped, axis=0)[pairs], axis=1)
        sigma = np.median(changes) / (2*np.sqrt(np.log(2)))
        band = min(sigma, _TILT_SIGMA) * np.sqrt(-2*np.log(.05/len(indices)))
        weight = _tilt_weight(reference @ initial[indices, :3, :3], up, pairs)
    active = supported & (indices != 0)
    return indices[active], up[active], reference, band, weight


def _solve(initial, accepted, gravity):
    n, m = len(initial), len(accepted)
    gravity = gravity or {}
    if any(type(k) is not int or not 0 <= k < n for k in gravity):
        raise ValueError("invalid gravity pose index")
    gravity_fit = _gravity_constraints(initial, gravity)
    if gravity_fit is not None:
        levels, up, reference, band, weight = gravity_fit
    if n == 1:
        return initial
    i = np.array([e.i for e in accepted], dtype=np.intp)
    j = np.array([e.j for e in accepted], dtype=np.intp)
    adjacency = sparse.csr_matrix((np.ones(m), (i, j)), shape=(n, n))
    if connected_components(adjacency, directed=False, return_labels=False) != 1:
        raise ValueError("disconnected pose graph after loop gating")
    deltas = np.stack([e.delta for e in accepted])
    sigma = np.repeat([[e.translation_sigma, e.rotation_sigma] for e in accepted], 3, axis=1)
    loops = np.array([e.loop for e in accepted])
    # Apply confidence after the independent initial-trajectory veto. A poor
    # measurement must never increase its own admission threshold.
    weights = np.array([e.residual_weight for e in accepted])[:, None]

    def retract(x):
        update = x.reshape(-1, 6)
        result = initial.copy()
        result[1:, :3, 3] += update[:, :3]
        result[1:, :3, :3] = Rotation.from_rotvec(update[:, 3:]).as_matrix() @ initial[1:, :3, :3]
        return result

    def residual(x):
        current = retract(x)
        errors = _errors(current, i, j, deltas) / sigma * weights
        # Cauchy loss per whole loop, keeping translation and rotation coupled.
        # A reassociation error in one axis downweights the entire observation.
        z = np.sum(np.square(errors[loops]), axis=1) / 3**2
        factors = np.divide(np.log1p(z), z, out=np.ones_like(z), where=z > 0)
        errors[loops] *= np.sqrt(factors[:, None])
        if gravity_fit is None:
            return errors.ravel()
        # Left rotation around the common vertical leaves this residual
        # unchanged. No absolute heading or body-level attitude is assumed.
        tilt = reference @ current[levels, :3, :3] - up
        if band:
            magnitude = np.linalg.norm(tilt, axis=1)
            # Preserve the full penalty on excess drift. Inside the noise
            # band allow gravity to correct noisy inter-frame registrations.
            tilt *= np.maximum(weight, 1 - band / np.maximum(magnitude, 1e-12))[:, None]
        tilt /= _TILT_SIGMA
        norm = np.sum(tilt**2, axis=1) / 3**2
        tilt *= np.sqrt(np.divide(np.log1p(norm), norm, out=np.ones_like(norm), where=norm > 0))[:, None]
        return np.concatenate((errors.ravel(), tilt.ravel()))

    # Two 6x6 blocks per measurement. Drop the anchor columns entirely.
    links = sparse.csr_matrix((np.ones(2 * m), (np.tile(np.arange(m), 2), np.r_[i, j])),
                              shape=(m, n))
    pattern = sparse.kron(links[:, 1:], np.ones((6, 6)), format="csr")
    if gravity_fit is not None:
        select = sparse.eye(n, format='csr')[levels, 1:]
        pattern = sparse.vstack((pattern, sparse.kron(select, np.ones((3, 6)))), format="csr")
    x0 = np.zeros(6 * (n - 1))
    if np.max(np.abs(residual(x0))) < 1e-9:
        return initial
    result = least_squares(residual, x0, jac_sparsity=pattern, x_scale="jac", max_nfev=50,
                           tr_options={"atol": 1e-9, "btol": 1e-9})
    if not result.success or not np.isfinite(result.cost):
        raise ValueError("pose graph did not converge")
    return retract(result.x)
