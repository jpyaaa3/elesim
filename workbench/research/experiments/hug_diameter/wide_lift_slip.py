"""Kinematic consistency check on the ideal two-corner lift branch.

Use the instantaneous material velocities at the cylinder contacts on
node1 and the gripper in the rotating arm plane. Object spin subtracts the
same R*omega from both relative tangential velocities, so the sum of their
absolute values is bounded below by their absolute difference. Integrate
this difference by midpoints and report numerical refinement. The estimate
only applies if these two contacts persist on the ideal path.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .extension_transfer import _ramp
from .reuse import digest
from .wide_lift_balance import dimensions
from .wide_lift_roll import tilted


def _perp(vectors):
    return vectors[..., ::-1]*[-1., 1.]


def material(d, states):
    """Reconstruct the supports and the joint origins of both contact links."""
    origin, step, h, inset, jaw, _, _ = dimensions()
    p = np.array([row['nodes_rad'] for row in states])
    theta = -np.cumsum(p, axis=1)
    along = np.stack((np.cos(theta), np.sin(theta)), axis=2)
    # Origins of node1 and node9. Both gripper claws are rigid on node9.
    starts = np.cumsum(along, axis=1)[:,[0,8]]*step+[origin,0.]
    along = along[:,[1,9]]
    center = np.array([row['center_xz_mm'] for row in states])
    bases = starts+np.array([[h],[jaw]])*_perp(along)
    spans = ((center[:,None]-bases)*along).sum(axis=2)
    spans = np.clip(spans, [inset,79.], [step-inset,139.])
    arms = bases+spans[:,:,None]*along-starts
    normals = (center[:,None]-arms-starts)/(d/2)
    if not np.allclose(np.linalg.norm(normals, axis=2), 1., atol=1e-6, rtol=0):
        raise ValueError('Contact branch changed')
    return theta[:,[1,9]], starts, center, arms, normals


def mismatch(d, states):
    theta, starts, c, arms, normals = material(d, states)
    delta = lambda values: np.diff(values, axis=0)
    mean = lambda values: .5*(values[1:]+values[:-1])
    # Motion of a fixed material point excludes changes in its abscissa
    # along the link. Differencing successive geometric contacts conflates
    # motion of the body with travel of the contact over its surface.
    movement = delta(starts)+delta(theta)[:,:,None]*_perp(mean(arms))
    relative = delta(c)[:,None]-movement
    tangential = (relative*_perp(mean(normals))).sum(axis=2)
    normal = (relative*mean(normals)).sum(axis=2)
    return dict(combined_slip_lower_estimate_mm=float(abs(tangential[:,0]-tangential[:,1]).sum()),
                integrated_abs_normal_residual_mm=abs(normal).sum(0).tolist(),
                ideal_center_change_mm=(c[-1]-c[0]).tolist())


def compare(d, q3):
    progress = np.arange(91.)
    angles = q3+(-5.-q3)*_ramp(progress, 0., 65.)
    loads = .15+8.85*np.cos(np.deg2rad(progress))
    states = [tilted(d, a, f, t-90.) for a,f,t in zip(angles, loads, progress, strict=True)]
    if min(min(s['proximal_N'][0], s['distal_N']) for s in states) <= 0:
        raise ValueError('Missing support')
    return dict(diameter_mm=d, initial_deg=q3, fine=mismatch(d, states), coarse=mismatch(d, states[::2]))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    rows = [compare(d,a) for d in [175,200,225,250] for a in [-35., -25., -15., -5.]]
    files = [Path(__file__).with_name(f'wide_lift_{k}.py') for k in ('roll','balance','slip')]
    data = dict(schema='hug-wide-rolling-contact-v1', source_sha256={f.name:digest(f) for f in files},
                fine_step_deg=1., coarse_step_deg=2., rows=rows)
    with output.open('x') as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(**vars(parser.parse_args()))
