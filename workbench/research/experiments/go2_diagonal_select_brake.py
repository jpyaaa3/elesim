"""Select frozen braking primitives using exclusively leftward simulation evidence."""
import argparse
import csv
from pathlib import Path

import numpy as np


def read_left_limits(path):
    limits = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if float(row['vy']) <= 0:
                continue
            key = int(row['wait']), float(row['heading']), float(row['vx'])
            if key in limits:
                raise ValueError(f'Duplicate left baseline for {key}')
            limits[key] = [10., .25, float(row['final_distance_cm']), float(row['peak_distance_cm'])]
    return limits


def select(directory, destination, radius):
    with np.load(directory / 'impulse.npz') as seed:
        centers = seed['centers']
    curves = None
    for path in sorted(directory.glob('generation-*.npz')):
        with np.load(path) as generation:
            metrics = generation['metrics']
            limits = generation['limits']
            candidates = generation['coefficients']
        if curves is None:
            if np.any(candidates[0]):
                raise ValueError('Selection requires an unseeded fit starting at the existing brake')
            curves = np.zeros_like(candidates[0])
            reference = metrics[:, 0]
            rank = np.maximum(reference[..., 0] / 10., reference[..., 1] / .25)
            rank[reference[..., 4] == 0] = np.inf
        ratio = np.maximum(metrics[..., 0] / 10., metrics[..., 1] / .25)
        valid = (metrics[..., 4] == 1) & (metrics[..., 2:4] <= limits[..., 2:4] - .01).all(-1)
        score = np.where(valid, ratio, np.inf)
        for i, j in np.ndindex(rank.shape):
            k = np.argmin(score[i, :, j])
            if score[i, k, j] < rank[i, j]:
                rank[i, j] = score[i, k, j]
                curves[i, j] = candidates[k, i, j]
    # Beyond the supported onset neighborhood use the unchanged load allocator.
    # The feature norm combines joint radians, 22 ms of velocity and normalized load.
    if curves is None:
        raise ValueError('No simulation candidates')
    np.savez_compressed(destination, centers=centers, coefficients=curves[:, :, :-1],
                        geometry=curves[:, :, -1], support_radius=radius,
                        left_calibration_ratio=rank)
    print('Left calibrated joint passes', int((rank <= 1).sum()), '/', rank.size)


def calibrate(checkpoint, candidate_dir, baseline_dir, destination):
    """Restrict each curve to observed successful left-side perturbations."""
    with np.load(checkpoint) as source:
        model = dict(source)
    shape = model['centers'].shape[:2]
    supported = np.full(shape, 1.e-5)
    first_failure = np.full(shape, np.inf)
    with (candidate_dir / 'braking.csv').open() as candidate, (baseline_dir / 'braking.csv').open() as baseline:
        rows = list(zip(csv.DictReader(candidate), csv.DictReader(baseline), strict=True))
    centers = np.loadtxt(candidate_dir / 'onset-center.csv', skiprows=1, dtype=int)
    distances = np.loadtxt(candidate_dir / 'onset-distance.csv', skiprows=1)
    def severity(row):
        return max(float(row['slip_mm']) / 10., float(row['max_cycle_net_deg']) / .25)

    for (after, before), center, distance in zip(rows, centers, distances, strict=True):
        if float(after['vy']) <= 0 or any(after[k] != before[k] for k in ('wait','heading','vx','vy')):
            raise ValueError('Expected matched leftward calibration trajectories')
        if distance > model['support_radius']:
            continue
        direction = int(float(after['vx']) < 0.)
        safe = int(after['stand_ok']) and severity(after) <= severity(before)
        safe &= all(float(after[k]) <= float(before[k]) for k in ('final_distance_cm', 'peak_distance_cm'))
        if safe:
            supported[center, direction] = max(supported[center, direction], distance)
        else:
            first_failure[center, direction] = min(first_failure[center, direction], distance)
    model['support_radius'] = np.minimum(supported, first_failure * .5)
    np.savez_compressed(destination, **model)


def canonical_diagonal_loads(load, right):
    """Return FL+RR and FR+RL after reflecting rightward measurements."""
    physical_a = load[:,0] + load[:,3]
    physical_b = load[:,1] + load[:,2]
    return np.where(right, physical_b, physical_a), np.where(right, physical_a, physical_b)


def select_capture(x,centers,outcomes,k,margin,tail,*,distance_only=False):
    if k==0:
        return 0
    gap=np.linalg.norm(centers-x,axis=1)
    ix=np.argsort(gap)[:k]
    w=1./(.02+gap[ix])**2
    w/=w.sum()
    m=outcomes[ix]
    # Require distance and Stand margins on neighboring, physically measured
    # starts. Rank the remaining captures by joint slip/yaw severity.
    distance=m[:,:,2:4]/m[:,:1,2:4]-1.
    worst=distance.max(axis=2)
    upper=(1-tail)*np.sum(w[:,None]*worst,axis=0)+tail*worst.max(axis=0)
    feasible=(upper<=-margin)&(m[:,:,4].min(0)>0)
    severity=np.maximum(m[:,:,0]/10.,m[:,:,1]/.25)
    score=(1-tail)*np.sum(w[:,None]*severity,axis=0)+tail*severity.max(0)
    feasible[0]=True
    if distance_only:
        if len(feasible)!=2:
            raise ValueError('Distance-only guard requires the original and one fixed capture')
        return int(feasible[1])
    return np.argmin(np.where(feasible,score,np.inf))


def validation_rank(rollouts, baseline):
    safe = (rollouts[:,2:4]<=baseline[:,2:4]).all(1) & (rollouts[:,4]>0)
    severity = np.maximum(rollouts[:,0]/10., rollouts[:,1]/.25)
    return int(safe.sum()), int((safe & (severity<=1)).sum()), -float(severity.mean())


def calibrate_rules(centers, metrics, extra=None, *, distance_only=False):
    """Select per-direction rules by withholding whole batches of eight starts."""
    n = len(centers)
    rules = []
    weights = (0.,) if extra is None else (0.,.3,1.,2.)
    for direction in range(2):
        values = metrics[:,:,direction]
        base = values[:,0]
        best = validation_rank(base,base), (0,0.,0.,0.)
        for gain in weights:
            x = centers[:,direction] if extra is None else np.column_stack(
                (centers[:,direction],gain*extra[:,direction]))
            for k in (2,4,8):
                for margin in (0.,.015,.035):
                    for tail in (.35,.75,1.):
                        indices = []
                        for i in range(n):
                            train = np.arange(n)//8 != i//8
                            indices.append(select_capture(x[i],x[train],values[train],k,margin,tail,distance_only=distance_only))
                        rank = validation_rank(values[np.arange(n),indices],base)
                        if rank>best[0]:
                            best = rank,(k,margin,tail,gain)
        rules.append(best[1] if extra is not None else best[1][:3])
        print('left withheld',direction,best,flush=True)
    return np.asarray(rules)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='left-only fine geometry fit')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--radius', type=float, default=.035)
    parser.add_argument('--calibrate', nargs=2, type=Path, metavar=('CANDIDATE','BASELINE'),
                        help='First positional argument is the frozen checkpoint for the paired perturbation runs')
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.directory, *args.calibrate, args.destination)
    else:
        select(args.directory, args.destination, args.radius)
