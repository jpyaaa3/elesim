"""A bounded local floor grid with an explicit flat Sim floor mode."""
import heapq
import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.vision.partial_cloud import reconstruct_view
from .contracts import planar,angle


def floor_cell_points(sensor,world_from_camera,*,resolution,max_cells,floor_z=0.,cell_window=None,
                      origin_xy=(0.,0.)):
    """Keep an actual depth witness per floor cell before cloud thinning.

    Occluded and invalid pixels contribute nothing. Returned measurements still
    pass the ordinary robot-volume filter and occupied-cell precedence.
    """
    from elesim_pilot.vision.floor_calibration import camera_transform
    pose=camera_transform(world_from_camera)
    depth=np.asarray(sensor.depth_raw,dtype=float)*sensor.depth_scale
    intr=sensor.intrinsics
    x=(np.arange(depth.shape[1])-intr.cx)/intr.fx
    y=(np.arange(depth.shape[0])-intr.cy)/intr.fy
    height=depth*(pose[2,0]*x[None,:]+pose[2,1]*y[:,None]+pose[2,2])+pose[2,3]
    v,u=np.nonzero(np.isfinite(depth)&(depth>=.1)&(depth<=5)&(abs(height-floor_z)<.025))
    z=depth[v,u]
    points=np.column_stack([x[u]*z,y[v]*z,z])@pose[:3,:3].T+pose[:3,3]
    cells=np.floor((points[:,:2]-np.asarray(origin_xy))/resolution).astype(int)
    if cell_window is not None:
        low,high=cell_window
        inside=np.all((cells>=low)&(cells<high),axis=1)
        cells,points=cells[inside],points[inside]
    # np.unique(axis=0) sorts structured records while holding the GIL on
    # large depth frames. Stable numeric-key sorting preserves the first
    # actual pixel in each cell without starving the feedback receiver.
    order=np.lexsort((cells[:,1],cells[:,0]))
    ordered=cells[order]
    first=np.r_[True,np.any(ordered[1:]!=ordered[:-1],axis=1)] if len(order) else np.zeros(0,bool)
    keep=order[first]
    if len(keep)>max_cells:raise RuntimeError('local map budget exceeded')
    return points[keep]


def integrate_observed_depth(grid, collision, measurement, camera_pose, base, body, center_xy):
    """Map one measured scene and remove intersections with its captured robot pose."""
    sensor = measurement.sensor
    collision.base = base.copy()
    cloud = reconstruct_view(sensor, np.ones(sensor.depth_raw.shape, bool), camera_pose,
                             max_points=6000).points_before
    centers = collision._centers(sensor.encoder_q)
    position = body['pos']
    rotation = Rotation.from_euler('xyz', body['rpy']).as_matrix()
    grid.recenter(center_xy)

    # Points outside every inflated sphere's enclosing box are already clear.
    # Round outward so a tangency still goes through the original distance test.
    inflated = np.nextafter(collision._radii[:, None] + .015, np.inf)
    lower = np.nextafter((centers - inflated).min(axis=0), -np.inf)
    upper = np.nextafter((centers + inflated).max(axis=0), np.inf)

    def exclude_robot(points):
        candidates = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
        keep = np.ones(len(points), dtype=bool)
        for start in range(0, len(candidates), 256):
            indices = candidates[start:start+256]
            gaps = np.linalg.norm(points[indices, None]-centers[None], axis=2)-collision._radii
            keep[indices] = np.all(gaps > .015, axis=1)
        environment = points[keep]
        body_local = (environment-position) @ rotation
        self_body = ((abs(body_local[:, 0]) < .4) & (abs(body_local[:, 1]) < .27)
                     & (body_local[:, 2] > -.4) & (body_local[:, 2] < .25))
        return environment[~self_body]

    environment = exclude_robot(cloud)
    collision.add_observed(environment)
    floor = exclude_robot(floor_cell_points(sensor, camera_pose, resolution=grid.resolution,
        max_cells=grid.max_cells, cell_window=grid.window, origin_xy=grid.origin))
    grid.observe(np.concatenate((environment, floor)))
    return len(floor)


class LocalMap:
    def __init__(self,resolution=.04,max_cells=40000,*,origin_xy=(0.,0.),assume_flat_floor=False):
        self.resolution=resolution;self.max_cells=max_cells
        self.origin=np.array(origin_xy,float,copy=True)
        if self.origin.shape!=(2,) or not np.isfinite(self.origin).all():raise ValueError('invalid map origin')
        self.origin.setflags(write=False)
        self.assume_flat_floor=assume_flat_floor
        self.free=set();self.blocked=set();self.revision=0;self.window=None
    def _floor_supported(self,cell):
        return cell in self.free or (self.assume_flat_floor and self.window is not None and self._inside(cell))
    def cell(self,xy):return tuple(np.floor((np.asarray(xy)[:2]-self.origin)/self.resolution).astype(int))
    def cell_centers(self,cells):return (np.asarray(cells).reshape(-1,2)+.5)*self.resolution+self.origin
    def recenter(self,xy):
        """Keep a capacity-derived local window; discarded cells become unknown."""
        xy=np.asarray(xy,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError('invalid local map center')
        width=int(np.sqrt(self.max_cells));low=np.asarray(self.cell(xy))-width//2
        high=low+width
        if self.window is not None and np.array_equal(low,self.window[0]):return
        self.window=(low,high)
        self.free={c for c in self.free if self._inside(c)}
        self.blocked={c for c in self.blocked if self._inside(c)}
        self.revision+=1
    def _inside(self,cell):
        return self.window is None or all(lo<=v<hi for v,lo,hi in zip(cell,*self.window))
    def observe(self,points,floor_z=0.):
        p=np.asarray(points,float)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)>100000 or not np.isfinite(p).all():raise ValueError('invalid map points')
        cells=np.floor((p[:,:2]-self.origin)/self.resolution).astype(int)
        height=p[:,2]
        if self.window is not None:
            low, high=self.window
            inside=np.all((cells>=low)&(cells<high),axis=1)
            cells, height=cells[inside], height[inside]
        self.revision+=1
        self.free.update(map(tuple,cells[abs(height-floor_z)<.025].tolist()))
        self.blocked.update(map(tuple,cells[(height>floor_z+.04)&(height<floor_z+1.7)].tolist()))
        self.free-=self.blocked
        if len(self.free|self.blocked)>self.max_cells:raise RuntimeError('local map budget exceeded')
    def footprint_free(self,pose,footprint,*,margin_m=0.):
        index = self._unsafe_integral()
        if index is not None and self._clear_boxes(np.array([pose]), self._local_box(footprint),
                                                   margin_m, index)[0]:
            return True
        return self._cell_union_free(pose, footprint, margin_m)

    def _cell_union_free(self, pose, footprint, margin_m):
        cells=self._footprint_cells(pose,footprint,margin_m=margin_m)
        return all(self._floor_supported(c) and c not in self.blocked for c in cells)
    def _footprint_raster(self,pose,footprint,margin_m):
        t=planar(pose);local=np.asarray(footprint,float)
        points=local@t[:2,:2].T+t[:2,3]
        if not np.isfinite(margin_m) or margin_m<0:raise ValueError('invalid footprint margin')
        # Footprint is an interior-filled sampling, not just its boundary.
        low=np.floor((points-self.origin-margin_m)/self.resolution).astype(int)
        high=np.floor((points-self.origin+margin_m)/self.resolution).astype(int)
        if not len(low):raise ValueError('empty transport footprint')
        origin=np.min(low,axis=0);shape=np.max(high,axis=0)-origin+2
        if np.prod(shape)>4*self.max_cells:raise ValueError('transport footprint raster budget exceeded')
        # Exact union of the same inclusive cell rectangles, without sorting
        # hundreds of thousands of duplicate structured records at fine grids.
        lower=low-origin;upper=high-origin+1
        # Accumulate duplicate corners exactly, including coincident +/- cells.
        x0, x1 = lower[:,0]*shape[1], upper[:,0]*shape[1]
        y0, y1 = lower[:,1], upper[:,1]
        size = int(np.prod(shape))
        delta = np.bincount(x0+y0, minlength=size)
        delta -= np.bincount(x0+y1, minlength=size)
        delta -= np.bincount(x1+y0, minlength=size)
        delta += np.bincount(x1+y1, minlength=size)
        return origin, delta.reshape(shape).cumsum(axis=0).cumsum(axis=1)>0

    def placement_checker(self, footprint, margin_m):
        """Fast rejection class for a single frozen planning revision."""
        revision = self.revision
        index = self._unsafe_integral()
        corners = self._local_box(footprint)
        rotations = {}
        local = np.asarray(footprint, float)
        def check(pose):
            if revision != self.revision:
                raise InterruptedError('map changed during placement search')
            if index is not None and self._clear_boxes(np.asarray([pose]), corners, margin_m, index)[0]:
                return None
            if not self.assume_flat_floor or self.window is None:
                return placement_rejection(self.footprint_status(pose, footprint, margin_m=margin_m))
            # On the flat map the integral contains only occupied cells.
            # Test each inclusive sample rectangle against it directly. Keep
            # the exact translation before rounding, including sub-cell shifts.
            yaw = float(pose[2])
            rotated = rotations.get(yaw)
            if rotated is None:
                rotated = np.ascontiguousarray((local @ planar(pose)[:2,:2].T).T)
                if len(rotations) < 32:
                    rotations[yaw] = rotated
            origin, shape, sums = index
            xy = rotated + np.asarray(pose[:2])[:,None] - np.asarray(self.origin)[:,None]
            low = np.floor((xy - margin_m)/self.resolution).astype(int) - origin[:,None]
            high = np.floor((xy + margin_m)/self.resolution).astype(int) - origin[:,None] + 1
            lo = low.min(axis=1)
            hi = high.max(axis=1)
            if np.prod(hi-lo+1) > 4*self.max_cells:
                raise ValueError('transport footprint raster budget exceeded')
            outside = (lo < 0).any() or (hi > shape).any()
            if outside:
                np.clip(low, 0, shape[:,None], out=low)
                np.clip(high, 0, shape[:,None], out=high)
            x,y = low
            u,v = high
            if (sums[u,v]-sums[x,v]-sums[u,y]+sums[x,y]).any():
                return 'blocked'
            return 'unknown' if outside else None
        return check

    def _footprint_cells(self,pose,footprint,*,margin_m=0.):
        origin, raster = self._footprint_raster(pose,footprint,margin_m)
        cells = np.argwhere(raster) + origin
        return [(int(x),int(y)) for x,y in cells]
    def footprint_status(self,pose,footprint,*,margin_m=0.):
        if self.assume_flat_floor and self.window is not None:
            # recenter() removes observations outside the window. Classify the
            # exact occupied raster in bulk, retaining raster-order witnesses.
            origin, raster = self._footprint_raster(pose,footprint,margin_m)
            total = int(raster.sum())
            shape = np.array(raster.shape)
            blocked_mask = np.zeros_like(raster)
            if self.blocked:
                indices = np.array(tuple(self.blocked), dtype=int) - origin
                x, y = indices[np.all((indices>=0) & (indices<shape), axis=1)].T
                blocked_mask[x,y] = raster[x,y]
            blocked = np.argwhere(blocked_mask) + origin
            low, high = np.clip(np.asarray(self.window) - origin, 0, shape)
            raster[low[0]:high[0], low[1]:high[1]] = False
            unknown = np.argwhere(raster) + origin
        else:
            cells=self._footprint_cells(pose,footprint,margin_m=margin_m)
            total = len(cells)
            blocked=[c for c in cells if c in self.blocked]
            unknown=[c for c in cells if not self._floor_supported(c) and c not in self.blocked]
        # _footprint_cells is in raster order. Keep the first rejection across
        # both categories, in addition to their existing world-space samples.
        first = min((tuple(group[0]) for group in (blocked, unknown) if len(group)), default=None)
        first_unsafe = None if first is None else dict(cell=list(map(int, first)),
            reason='blocked' if first in self.blocked else 'unknown', xy_m=self.cell_centers([first])[0].tolist())
        return dict(first_unsafe=first_unsafe,total_cells=total,unknown_cells=len(unknown),blocked_cells=len(blocked),
            unknown_xy_m=self.cell_centers(unknown[:16]).tolist(),
            blocked_xy_m=self.cell_centers(blocked[:16]).tolist())
    def _unsafe_integral(self):
        """Index a map snapshot for the sampled inclusive rectangle checks."""
        if self.assume_flat_floor and self.window is not None:
            origin,high=self.window
            shape=high-origin
            unsafe=np.zeros(tuple(shape),dtype=np.int32)
        elif self.assume_flat_floor or not self.free:
            return None
        else:
            cells=np.array(tuple(self.free),dtype=np.int64)
            origin=cells.min(axis=0);shape=cells.max(axis=0)-origin+1
            # Sparse observations can span distant islands.
            if int(shape[0])*int(shape[1])>4*self.max_cells:
                return None
            unsafe=np.ones(tuple(shape),dtype=np.int32)
            relative=cells-origin
            unsafe[relative[:,0],relative[:,1]]=0
        if self.blocked:
            blocked=np.array(tuple(self.blocked),dtype=np.int64)-origin
            blocked=blocked[np.all((blocked>=0)&(blocked<shape),axis=1)]
            unsafe[blocked[:,0],blocked[:,1]]=1
        summed=np.zeros(tuple(shape+1),dtype=np.int32)
        summed[1:,1:]=unsafe.cumsum(axis=0,dtype=np.int32).cumsum(axis=1,dtype=np.int32)
        return origin,shape,summed

    @staticmethod
    def _local_box(footprint):
        points = np.asarray(footprint, float)
        if not len(points):
            raise ValueError('empty transport footprint')
        low, high = points.min(axis=0), points.max(axis=0)
        return np.array([low, [low[0], high[1]], high, [high[0], low[1]]])

    def _clear_boxes(self, samples, corners, margin, index):
        """A clear enclosing rectangle proves its entire sampled footprint free."""
        if not np.isfinite(margin) or margin < 0.:
            raise ValueError('invalid footprint margin')
        if samples.ndim != 2 or samples.shape[1] != 3 or not np.isfinite(samples).all():
            raise ValueError('invalid finite vector')
        origin, shape, summed = index
        yaw = samples[:, 2]
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        x = samples[:, 0, None] + c*corners[:, 0] - s*corners[:, 1]
        y = samples[:, 1, None] + s*corners[:, 0] + c*corners[:, 1]
        low = np.column_stack((x.min(axis=1), y.min(axis=1)))
        high = np.column_stack((x.max(axis=1), y.max(axis=1)))
        # Expand by one cell for roundoff at grid boundaries. An inconclusive
        # box falls back to the original individual point/margin rectangles.
        low = np.floor((low-self.origin-margin)/self.resolution).astype(int)-origin-1
        upper = np.floor((high-self.origin+margin)/self.resolution).astype(int)-origin+2
        inside = np.all((low >= 0) & (upper <= shape), axis=1)
        inside &= np.prod(upper-low+1, axis=1) <= 4*self.max_cells
        i, j = low[inside].T
        k, l = upper[inside].T
        clear = np.zeros(len(samples), dtype=bool)
        clear[inside] = (summed[k,l]-summed[i,l]-summed[k,j]+summed[i,j]) == 0
        return clear

    def sweep_snapshot(self, footprint):
        """First unsafe pose for any margin using one index per map revision.

        A motion operation owns this closure for its fixed transport footprint.
        Rebuild lazily after an observation or a change to the map window.
        """
        revision = index = corners = None

        def first_unsafe(a, b, *, margin_m=0.):
            nonlocal revision, index, corners
            if revision != self.revision:
                revision = self.revision
                index = self._unsafe_integral()
                corners = self._local_box(footprint) if index is not None else None
            return self._first_unsafe_pose(a, b, footprint, margin_m, index, corners)

        return first_unsafe

    def sweep_checker(self, footprint, *, margin_m=0.):
        revision = self.revision
        first_unsafe = self.sweep_snapshot(footprint)

        def clear(a, b):
            if self.revision != revision:
                return False
            return first_unsafe(a, b, margin_m=margin_m) is None and self.revision == revision
        return clear

    def _first_unsafe_pose(self,a,b,footprint,margin_m,index,corners=None):
        a,b=np.asarray(a,float),np.asarray(b,float);d=b-a;d[2]=angle(d[2])
        n=max(1,int(np.ceil(max(np.linalg.norm(d[:2])/(self.resolution/2),abs(d[2])/.05))))
        samples=a+np.linspace(0,1,n+1)[:,None]*d
        if index is None:
            return next((pose for pose in samples if not self._cell_union_free(
                pose,footprint,margin_m)),None)
        origin,shape,summed=index
        local=np.asarray(footprint,float)
        if not np.isfinite(margin_m) or margin_m<0:raise ValueError('invalid footprint margin')
        if corners is None:
            corners = self._local_box(local)
        for pose in samples[~self._clear_boxes(samples, corners, margin_m, index)]:
            t=planar(pose);points=local@t[:2,:2].T+t[:2,3]
            low=np.floor((points-self.origin-margin_m)/self.resolution).astype(int)
            high=np.floor((points-self.origin+margin_m)/self.resolution).astype(int)
            if not len(low):raise ValueError('empty transport footprint')
            extent=high.max(axis=0)-low.min(axis=0)+2
            if np.prod(extent)>4*self.max_cells:raise ValueError('transport footprint raster budget exceeded')
            low-=origin;high-=origin
            if np.any(low<0) or np.any(high>=shape):return pose
            # Every original sample contributes this exact inclusive cell
            # rectangle. Its union is free iff each rectangle has zero unsafe
            # cells; summed areas avoid rebuilding that union at every pose.
            upper=high+1
            count=(summed[upper[:,0],upper[:,1]]-summed[low[:,0],upper[:,1]]
                -summed[upper[:,0],low[:,1]]+summed[low[:,0],low[:,1]])
            if np.any(count):return pose
        return None

    def first_unsafe_pose(self,a,b,footprint,*,margin_m=0.):
        return self._first_unsafe_pose(a,b,footprint,margin_m,self._unsafe_integral())

    def segment_free(self,a,b,footprint,*,margin_m=0.):
        return self.first_unsafe_pose(a,b,footprint,margin_m=margin_m) is None

    def path(self,start,goal,footprint,*,max_expansions=6000,margin_m=0.,cancelled=lambda:False,
             _translation_edges=None):
        start,goal=np.asarray(start,float),np.asarray(goal,float)
        index=self._unsafe_integral()
        def clear(a,b):
            return self._first_unsafe_pose(a,b,footprint,margin_m,index) is None
        if cancelled():raise InterruptedError('base path cancelled')
        if clear(start,goal):return np.array([start,goal])
        # Translate at start yaw. An exact clear connection to the final
        # pose, including its turn, is part of the search goal.
        if not self.footprint_free(start,footprint,margin_m=margin_m):raise ValueError('current footprint not observed free')
        first,last=self.cell(start),self.cell(goal)
        poses={first:start}
        queue=[(0.,0,first)];cost={first:0};parent={};expanded=0
        while queue and expanded<max_expansions:
            _,steps,c=heapq.heappop(queue)
            if steps!=cost[c]:continue
            if expanded%32==0 and cancelled():raise InterruptedError('base path cancelled')
            expanded+=1
            before=poses[c]
            if abs(c[0]-last[0])+abs(c[1]-last[1])<=1 and clear(before,goal):
                cells=[c]
                while cells[-1]!=first:cells.append(parent[cells[-1]])
                return np.array([poses[cell] for cell in reversed(cells)]+[goal])
            new=steps+1
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                nxt=(c[0]+dx,c[1]+dy)
                if new>=cost.get(nxt,float('inf')):continue
                p=np.r_[self.cell_centers([nxt])[0],start[2]]
                if _translation_edges is None:
                    admitted=clear(before,p)
                else:
                    # Sibling grasp candidates have different goals but the
                    # same source pose, footprint, margin and map revision.
                    edge=(c,nxt)
                    admitted=_translation_edges.get(edge)
                    if admitted is None:
                        admitted=clear(before,p)
                        if len(_translation_edges)<60_000:_translation_edges[edge]=admitted
                if not admitted:continue
                poses[nxt]=p
                cost[nxt]=new;parent[nxt]=c
                heapq.heappush(queue,(new+np.linalg.norm(np.array(nxt)-last),new,nxt))
        raise ValueError('no observed-free local base path')


def rectangular_footprint(bounds,spacing=.02,padding=.03):
    bounds=np.asarray(bounds,float)
    if bounds.shape!=(2,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):
        raise ValueError('invalid transport envelope')
    axes=[np.linspace(lo-padding,hi+padding,max(2,int(np.ceil((hi-lo+2*padding)/spacing))+1)) for lo,hi in bounds]
    return np.array(np.meshgrid(*axes)).reshape(2,-1).T


def transport_footprint(centers, radii, body_bounds=((- .38,.38),(-.25,.25)),spacing=.02,padding=.02):
    """Union of filled sphere projections and body, retaining concave gaps."""
    centers=np.asarray(centers,float);radii=np.asarray(radii,float)
    if centers.ndim!=2 or centers.shape[1]!=3 or radii.shape!=(len(centers),):raise ValueError('invalid transport spheres')
    body=np.rint(rectangular_footprint(body_bounds,spacing,padding)/spacing).astype(int)
    if not len(centers):
        return np.unique(body,axis=0)*spacing
    xy=centers[:,:2]
    bounds=radii[:,None]+padding
    low=np.minimum(body.min(axis=0),np.floor(((xy-bounds).min(axis=0))/spacing).astype(int)-1)
    high=np.maximum(body.max(axis=0),np.ceil(((xy+bounds).max(axis=0))/spacing).astype(int)+1)
    shape=tuple(high-low+1)
    dense=np.zeros(shape,bool) if int(shape[0])*int(shape[1])<=4_000_000 else None
    sparse=set() if dense is None else None

    def mark(cells):
        if dense is not None:
            i,j=(cells-low).T
            dense[i,j]=True
        else:
            sparse.update(map(tuple,np.unique(cells,axis=0)))

    mark(body)
    ordered=np.argsort(radii,kind='stable')
    unique,counts=np.unique(radii,return_counts=True)
    groups=np.split(xy[ordered],np.cumsum(counts)[:-1])
    for radius,group in zip(unique,groups):
        r=radius+padding
        axis=np.arange(-r,r+spacing*.5,spacing)
        disk=np.array(np.meshgrid(axis,axis)).reshape(2,-1).T
        disk=disk[np.linalg.norm(disk,axis=1)<=r]
        if not len(disk):
            continue
        # Preserve the former world-coordinate rounding, including its
        # half-cell ties. Batch repeated disks and mark the union directly.
        batch=max(1,262_144//len(disk))
        for start in range(0,len(group),batch):
            cells=np.rint((group[start:start+batch,None,:]+disk)/spacing).astype(int)
            mark(cells.reshape(-1,2))
    occupied=(np.argwhere(dense)+low if dense is not None else np.asarray(sorted(sparse)))
    return occupied*spacing


def placement_rejection(status):
    return 'blocked' if status['blocked_cells'] else 'unknown' if status['unknown_cells'] else None
