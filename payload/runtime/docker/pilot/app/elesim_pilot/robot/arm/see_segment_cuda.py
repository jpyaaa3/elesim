"""Search-only FP64 self-clearance certificates in the resident Pilot worker."""
import numpy as np
import torch
import triton
import triton.language as tl

from .self_collision import ArmSelfCollision


@triton.jit
def _place_points(local, owners, poses, placed, POINTS: tl.constexpr, LINKS: tl.constexpr,
                  TILE: tl.constexpr):
    row = tl.program_id(0)
    point = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = point < POINTS
    owner = tl.load(owners + point, valid, 0)
    transform = poses + (row * LINKS + owner) * 12
    x = tl.load(local + point*3, valid, 0.)
    y = tl.load(local + point*3 + 1, valid, 0.)
    z = tl.load(local + point*3 + 2, valid, 0.)
    dest = placed + (row * POINTS + point) * 3
    for axis in tl.static_range(3):
        t = transform + axis * 4
        world = tl.load(t)*x + tl.load(t+1)*y + tl.load(t+2)*z + tl.load(t+3)
        tl.store(dest+axis, world, valid)


@triton.jit
def _clearances(xyz, radii, bounds, ranges, required, result, ambiguous,
                POINTS: tl.constexpr, CENTER_START: tl.constexpr, NP: tl.constexpr, TILE: tl.constexpr):
    q, pair = tl.program_id(0), tl.program_id(1)
    record = ranges + pair * 6
    a, b = tl.load(record), tl.load(record + 1)
    ia, ib = tl.load(record + 2), tl.load(record + 3)
    na, nb = tl.load(record + 4), tl.load(record + 5)
    center = xyz + (q * POINTS + CENTER_START) * 3
    dx = tl.load(center+a*3)-tl.load(center+b*3)
    dy = tl.load(center+a*3+1)-tl.load(center+b*3+1)
    dz = tl.load(center+a*3+2)-tl.load(center+b*3+2)
    lower = tl.sqrt(dx*dx+dy*dy+dz*dz)-tl.load(bounds+a)-tl.load(bounds+b)
    gap = tl.load(required+pair)
    edge = tl.abs(lower-gap-.03) <= 1.e-10
    if lower <= gap + .03:
        lower = float("inf") + lower * 0.
        lanes = tl.arange(0, TILE)
        for k in range(tl.cdiv(na*nb, TILE)):
            ij = k*TILE+lanes
            valid = ij < na*nb
            l, r = ia+ij//nb, ib+ij%nb
            pos = xyz + q*POINTS*3
            x = tl.load(pos+3*l,valid,0.)-tl.load(pos+3*r,valid,0.)
            y = tl.load(pos+3*l+1,valid,0.)-tl.load(pos+3*r+1,valid,0.)
            z = tl.load(pos+3*l+2,valid,0.)-tl.load(pos+3*r+2,valid,0.)
            distance = tl.sqrt(x*x+y*y+z*z)-tl.load(radii+l,valid,0.)-tl.load(radii+r,valid,0.)
            lower = tl.minimum(lower,tl.min(tl.where(valid,distance,float("inf")),0))
    tl.store(result+q*NP+pair, lower-gap)
    tl.store(ambiguous+q*NP+pair, edge | (tl.abs(lower-gap)<=1.e-10))


class SegmentBatch:
    def __init__(self, model_dir, uncertainty, margin, cover_claw_travel, *, device="cuda"):
        self.arm = arm = ArmSelfCollision(model_dir, margin_m=margin, joint_uncertainty=uncertainty,
                                           cover_claw_travel=cover_claw_travel)
        self.device = torch.device(device)
        lengths = [len(arm.radii[n]) for n in arm.names]
        offsets = np.cumsum([0, *lengths])
        indices = {n:i for i,n in enumerate(arm.names)}
        ranges = []
        for left,right in arm.pairs:
            i,j = indices[left],indices[right]
            ranges.append([i,j,offsets[i],offsets[j],lengths[i],lengths[j]])
        self.ranges = torch.tensor(ranges, dtype=torch.int32, device=self.device)
        self.radii = self.tensor(np.concatenate([arm.radii[n] for n in arm.names]))
        self.bounds = self.tensor([arm.local_bound[n] for n in arm.names])
        # Sphere geometry is immutable. Transfer only reference FK transforms per pose.
        self.local_points = self.tensor(np.vstack([*(arm.local[n] for n in arm.names),
                                                   *(arm.local_center[n] for n in arm.names)]))
        self.point_owners = torch.as_tensor(
            np.r_[np.repeat(np.arange(len(lengths)), lengths), np.arange(len(lengths))],
            dtype=torch.int32, device=self.device)
        self.required = self.tensor(arm.required_gap)
        self.lipschitz = self.tensor(arm.pair_lipschitz)

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)

    def gaps(self, positions):
        if len(positions) > 256:
            blocks = [self.gaps(positions[i:i+256]) for i in range(0, len(positions), 256)]
            return (torch.cat([g for g, _, _ in blocks]), np.concatenate([v for _, v, _ in blocks]),
                    sum(e for _, _, e in blocks))
        arm = self.arm
        unique, inverse = np.unique(positions, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        transforms = []
        for q in unique:
            poses = arm.link_poses(q)
            transforms.append([poses[n][:3] for n in arm.names])
        rows, points = len(unique), len(self.local_points)
        placed = torch.empty((rows, points, 3), dtype=torch.float64, device=self.device)
        _place_points[(rows, triton.cdiv(points, 128))](
            self.local_points, self.point_owners, self.tensor(np.asarray(transforms)), placed,
            points, len(arm.names), 128, enable_fp_fusion=False)
        out = torch.empty((rows, len(arm.pairs)), dtype=torch.float64, device=self.device)
        uncertain = torch.empty_like(out, dtype=torch.bool)
        _clearances[out.shape](placed, self.radii, self.bounds, self.ranges, self.required, out,
            uncertain, points, arm.sphere_count, len(arm.pairs), 256, enable_fp_fusion=False)
        summary = torch.stack((out.amin(dim=1), uncertain.any(dim=1)), dim=1).cpu().numpy()
        boundary = np.flatnonzero(summary[:, 1])
        if len(boundary):
            exact = np.stack([arm.pair_clearances(unique[i]) - arm.required_gap for i in boundary])
            out[torch.as_tensor(boundary, device=self.device)] = self.tensor(exact)
            summary[boundary, 0] = exact.min(axis=1)
        return out[torch.as_tensor(inverse, device=self.device)], summary[inverse, 0], len(boundary)

    def certify(self, starts, goals):
        arm = self.arm
        a,b = (np.stack([arm._q(q) for q in arr]) for arr in (starts,goals))
        n = len(a)
        if not 1 <= n == len(b) <= 32:
            raise ValueError("invalid segment batch size")
        rows = np.arange(n)
        checks = np.where(np.any(a!=b,axis=1),2,1)
        minimum = np.full(n,np.inf)
        accepted = np.ones(n,dtype=bool)
        gaps, surplus, edges = self.gaps(np.concatenate((a,b)))
        left,right = gaps[:n],gaps[n:]
        endpoint = np.minimum(surplus[:n], surplus[n:])
        if not np.isfinite(endpoint).all():
            raise ValueError("invalid endpoint clearance")
        rejected = endpoint <= 0
        minimum[rejected] = endpoint[rejected]
        accepted[rejected] = False
        reason = np.where(rejected,'self_collision_or_margin','continuous_sphere_separation').astype(object)
        while len(rows):
            movement = self.tensor(np.abs(b-a)) @ self.lipschitz.T
            lower = (torch.minimum(left,right)-.5*movement).amin(dim=1).cpu().numpy()
            if not np.isfinite(lower).all():
                raise ValueError("invalid interval bound")
            for i in np.flatnonzero(np.abs(lower)<=1.e-10):
                ca,cb = [arm.pair_clearances(q)-arm.required_gap for q in (a[i],b[i])]
                lower[i] = np.min(np.minimum(ca,cb)-.5*(arm.pair_lipschitz@abs(b[i]-a[i])))
                edges += 1
            done = (lower>0) & accepted[rows]
            np.minimum.at(minimum,rows[done],lower[done])
            keep = np.flatnonzero((lower<=0) & accepted[rows])
            if not len(keep):
                break
            # An accepted path has the same subdivision tree in either traversal
            # order. If this tree exceeds the CPU limit, no acceptance is possible.
            add = np.bincount(rows[keep],minlength=n)
            exhausted = checks + add > 4096
            if exhausted.any():
                reason[exhausted] = 'collision_certificate_budget'
                accepted[exhausted] = False
                minimum[exhausted] = 0.
                checks[exhausted] = 4096
                keep = keep[~exhausted[rows[keep]]]
                if not len(keep):
                    break
            indices = torch.as_tensor(keep, device=self.device)
            rows, a, b = rows[keep], a[keep], b[keep]
            left, right = left[indices], right[indices]
            checks += np.bincount(rows,minlength=n)
            mid = (a+b)*.5
            middle, surplus, extra = self.gaps(mid)
            edges += extra
            if not np.isfinite(surplus).all():
                raise ValueError("invalid midpoint clearance")
            bad = surplus<=0
            accepted[rows[bad]]=False
            reason[rows[bad]]='self_collision_on_path'
            np.minimum.at(minimum,rows[bad],surplus[bad])
            rows = np.tile(rows,2)
            a,b = np.concatenate((a,mid)),np.concatenate((mid,b))
            left,right = torch.cat((left,middle)),torch.cat((middle,right))
        return [dict(accepted=bool(ok), reason=r, checked_configurations=int(k),minimum_margin_m=float(v))
                for ok,r,k,v in zip(accepted,reason,checks,minimum)], edges, int(np.count_nonzero(reason=='collision_certificate_budget'))
