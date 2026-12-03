"""Outer bounds on the arm sphere centers over independent joint intervals."""
import numpy as np

from scipy.spatial.transform import Rotation


def sphere_intervals(arm, q, half_span):
    centers = {}
    widths = {}
    frames = {arm.base: (np.eye(4), np.zeros((4, 4)))}
    for joint in arm.joints:
        mid = joint['t'].copy()
        rad = np.zeros((4, 4))
        i = joint['index']
        if i is not None:
            axis = joint['axis']
            value = joint['multiplier']*q[i] + joint['offset']
            spread = abs(joint['multiplier'])*half_span[i]
            rotation = joint['t'][:3, :3]
            if joint['kind'] == 'prismatic':
                vector = rotation @ axis
                mid[:3, 3] += vector*value
                rad[:3, 3] = abs(vector)*spread
            else:
                # Rodrigues' formula. Bound sin and cos about the midpoint
                # using Taylor's theorem with |second derivative| <= 1.
                angle = value*np.linalg.norm(axis)
                spread *= np.linalg.norm(axis)
                unit = axis/np.linalg.norm(axis)
                skew = np.cross(unit, np.eye(3)).T
                sin_rad = min(2., abs(np.cos(angle))*spread + spread**2/2)
                cos_rad = min(2., abs(np.sin(angle))*spread + spread**2/2)
                rad[:3, :3] = abs(rotation @ skew)*sin_rad + abs(rotation @ (skew@skew))*cos_rad
                mid[:3, :3] = rotation @ Rotation.from_rotvec(axis*value).as_matrix()
        parent, error = frames[joint['parent']]
        frames[joint['child']] = (parent @ mid, abs(parent) @ rad + error @ (abs(mid)+rad))
    for name in arm.names:
        pose, error = frames[name]
        centers[name] = arm.local[name] @ pose[:3, :3].T + pose[:3, 3]
        widths[name] = abs(arm.local[name]) @ error[:3, :3].T + error[:3, 3] + 1e-12
    return centers, widths


def sphere_sets_separated(a, b, centers, widths, radii, margin):
    left, right = centers[a], centers[b]
    wa, wb = widths[a], widths[b]
    lower = left - wa - radii[a][:, None]
    upper = left + wa + radii[a][:, None]
    other_low = right - wb - radii[b][:, None]
    other_high = right + wb + radii[b][:, None]
    if np.any(np.maximum(lower.min(0) - other_high.max(0), other_low.min(0) - upper.max(0)) > margin):
        return True
    gap = np.maximum(abs(left[:, None]-right)-wa[:, None]-wb, 0.)
    required = radii[a][:, None]+radii[b]+margin
    return bool(np.all(np.einsum('ijk,ijk->ij', gap, gap) > required**2))


def roll_sweep(arm, q, half_angle, other_span):
    """Certify self separation along roll and return exact circle data for the scene."""
    poses = arm.link_poses(q)
    joint, = [j for j in arm.joints if j['index'] == 1]
    frame = poses[joint['parent']] @ joint['t']
    axis = frame[:3, :3] @ joint['axis']
    axis /= np.linalg.norm(axis)
    basis = np.eye(3)[np.argmin(abs(axis))]
    basis -= axis * (axis @ basis)
    basis /= np.linalg.norm(basis)
    ortho = np.cross(axis, basis)
    centers, radial, tangent = [], [], []
    rings = {}
    for name in arm.names:
        xyz = arm.local[name] @ poses[name][:3, :3].T + poses[name][:3, 3]
        v = xyz-frame[:3, 3]
        axial = v @ axis
        normal = v-axial[:, None]*axis
        rings[name] = (axial, np.linalg.norm(normal, axis=1), np.arctan2(v@ortho, v@basis))
        moving = any(arm.joints[i]['index'] == 1 for i in arm.ancestry[name])
        centers.append(xyz)
        radial.append(normal if moving else np.zeros_like(normal))
        tangent.append(np.cross(axis, radial[-1]))

    gaps = arm.pair_clearances(q)-arm.required_gap
    extra = arm.pair_lipschitz @ other_span
    for i in np.flatnonzero(gaps <= arm.pair_lipschitz[:, 1]*half_angle + extra):
        a, b = arm.pairs[i]
        if arm.pair_lipschitz[i, 1] == 0:
            raise ValueError(f'manual arm path blocked: self-collision margin between {a} and {b}')
        xa, ra, pa = rings[a]
        xb, rb, pb = rings[b]
        # Only one of the two links rotates. Its closest point on the
        # circular arc is either aligned in azimuth or at an arc endpoint.
        angle = abs((pa[:, None]-pb+np.pi) % (2*np.pi)-np.pi)
        remainder = np.maximum(angle-half_angle, 0.)
        distance2 = ((xa[:, None]-xb)**2 + (ra[:, None]-rb)**2
                     + 4*ra[:, None]*rb*np.sin(remainder/2)**2)
        required = arm.radii[a][:, None]+arm.radii[b]+arm.required_gap[i]+extra[i]
        if np.any(distance2 <= (required+1e-12)**2):
            raise ValueError(f'manual arm path blocked: roll self-collision margin between {a} and {b}')
    return np.concatenate(centers), np.concatenate(radial), np.concatenate(tangent)
