"""Rigid Go2 geometry and a level world floor in the planner's plate frame."""
from __future__ import annotations

import copy
import numpy as np
from scipy.spatial.transform import Rotation


# Body coordinates. The two head boxes enclose the cylinder and lower sphere.
BODY_MIN = np.array([[-.1881, -.04675, -.057], [.235, -.05, -.035], [.246, -.047, -.107]])
BODY_MAX = np.array([[.1881, .04675, .057], [.335, .05, .055], [.340, .047, -.013]])
BODY_NAMES = ('elesim_go2_trunk', 'elesim_go2_head_upper', 'elesim_go2_head_lower')
FLOOR = 'elesim_go2_floor'


def collision_frame(frame_from_plate):
    """Validate a plate-to-body or plate-to-world transform for both planners."""
    transform = np.ascontiguousarray(frame_from_plate, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('invalid Go2 collision frame')
    r = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0) or np.linalg.det(r) < 0):
        raise ValueError('Go2 collision frame must be rigid')
    return transform


def _plate_box(frame_from_plate, center, dims):
    transform = collision_frame(frame_from_plate)
    r = transform[:3, :3]
    xyz = r.T @ (center - transform[:3, 3])
    xyzw = Rotation.from_matrix(r.T).as_quat()
    return dict(pose=[*xyz.tolist(), *xyzw[[3, 0, 1, 2]].tolist()], dims=list(map(float, dims)))


def body_world(body_from_plate):
    return {'cuboid': {
        name: _plate_box(body_from_plate, (low+high)/2, high-low)
        for name, low, high in zip(BODY_NAMES, BODY_MIN, BODY_MAX, strict=True)
    }}


def floor_world(static, world_from_plate):
    """Center the slab on the plate projection to cover the arm at any world XY."""
    world = copy.deepcopy(static)
    boxes = world.setdefault('cuboid', {})
    if not isinstance(boxes, dict) or any(
            name in group for group in world.values() if isinstance(group, dict)
            for name in (*BODY_NAMES, FLOOR)):
        raise ValueError('invalid cuboid mapping or reserved Go2 obstacle name')
    # Top is world Z=0, independent of base tilt. Keep the slab stationary in
    # world coordinates for the duration of this stationary-base plan.
    frame = np.asarray(world_from_plate, dtype=float)
    if frame.shape != (4, 4):
        raise ValueError('invalid Go2 collision frame')
    boxes[FLOOR] = _plate_box(frame, np.array([*frame[:2, 3], -1.]), [4., 4., 2.])
    return world


def apply_mounted_geometry(kin, profile):
    """Adapt a private copy of the planning model, never the CPU guard's input."""
    spheres = kin['collision_spheres']
    ignores = kin['self_collision_ignore']
    excluded = {b for a, links in ignores.items() for b in links if a == 'plate'}
    excluded.update(a for a, links in ignores.items() if 'plate' in links)
    if kin['base_link'] != 'plate' or excluded != {'housing'}:
        raise ValueError('unexpected plate attachment exclusions')
    boxes = np.asarray(profile['plate_boxes_m'], float)
    if (boxes.shape != (2, 2, 3) or not np.isfinite(boxes).all()
            or np.any(boxes[:, 0] >= boxes[:, 1])):
        raise ValueError('invalid plate cuboids')
    replacements = profile['spheres_m']
    required = {'housing', 'gripper_claw_left', 'gripper_claw_right'}
    if set(replacements) not in (required, required | {'node0'}):
        raise ValueError('incomplete mounted collision geometry')
    for name, rows in replacements.items():
        data = np.asarray(rows, float)
        if (data.ndim != 2 or data.shape[1] != 4 or not len(data)
                or not np.isfinite(data).all() or np.any(data[:, 3] <= 0)):
            raise ValueError('invalid mounted collision spheres')
        spheres[name] = [dict(center=row[:3], radius=row[3]) for row in rows]
    # Keep the fixed FK root. Only its role in moving-sphere queries changes.
    kin['collision_link_names'].remove('plate')
    kin['self_collision_buffer'].pop('plate')
    ignores.pop('plate', None)
    for links in ignores.values():
        if 'plate' in links:
            links.remove('plate')
    return boxes, spheres.pop('plate')


def plate_world(boxes):
    return {'cuboid': {f'elesim_plate_{i}': _plate_box(np.eye(4), (low+high)/2, high-low)
                       for i, (low, high) in enumerate(boxes)}}


def plate_floor_gap(boxes, world_from_plate):
    normal = np.asarray(world_from_plate)[2, :3]
    bottom = np.where(normal >= 0, boxes[:, 0], boxes[:, 1])
    return float(np.min(bottom @ normal) + world_from_plate[2][3])


class BodyQueries:
    """Keep per-rollout CUDA buffers separate for body and fixed plate queries."""

    _plate = None

    def bind_attachment(self, kinematics, count, expected):
        link = 'housing' if self._plate is not None else 'plate'
        indices = kinematics.get_sphere_index_from_link_name(link)
        if not expected or indices.numel() != expected or kinematics.link_sphere_idx_map.numel() != count:
            raise ValueError('cuRobo attachment sphere mapping mismatch')
        mask = self.tensor_args.to_device(np.ones(count, dtype=np.float32))
        mask[indices] = 0.
        self._moving = mask

    def _combined(self, method, query_sphere, collision_query_buffer, *args, **kwargs):
        ordinary = getattr(super(), method)(query_sphere, collision_query_buffer, *args, **kwargs)

        def extra(checker, key, spheres):
            buffer = getattr(collision_query_buffer, key, None)
            if buffer is None:
                buffer = type(collision_query_buffer)()
                setattr(collision_query_buffer, key, buffer)
            buffer.update_buffer_shape(spheres.shape, self.tensor_args, checker.collision_types)
            cost = getattr(checker, method)(spheres, buffer, *args, **kwargs)
            if cost.shape != spheres.shape[:-1] or cost.shape[-1] != self._moving.shape[0]:
                raise ValueError('unexpected cuRobo obstacle query shape')
            return cost

        body = extra(self._body, '_elesim_body', query_sphere)
        if self._plate is None:
            return ordinary + body * self._moving
        # Housing slides in the plate rails. Its own collision with the Go2,
        # floor, target and other arm links remains active. Mask the input too
        # so a fused backward pass cannot add a rail gradient.
        filtered = query_sphere * self._moving[:, None]
        plate = extra(self._plate, '_elesim_plate', filtered)
        return ordinary + body + plate * self._moving

    def get_sphere_distance(self, *args, **kwargs):
        return self._combined('get_sphere_distance', *args, **kwargs)

    def get_sphere_collision(self, *args, **kwargs):
        return self._combined('get_sphere_collision', *args, **kwargs)

    def get_swept_sphere_distance(self, *args, **kwargs):
        return self._combined('get_swept_sphere_distance', *args, **kwargs)

    def get_swept_sphere_collision(self, *args, **kwargs):
        return self._combined('get_swept_sphere_collision', *args, **kwargs)


def mounted_checker(tensor_args, world_config, body_from_plate, plate_boxes=None, fixed_probe=None):
    from curobo.geom.sdf.world import CollisionCheckerType, WorldCollisionConfig
    from curobo.geom.sdf.world_mesh import WorldMeshCollision
    from curobo.geom.types import WorldConfig

    class MountedWorld(BodyQueries, WorldMeshCollision):
        pass

    def config(world, cache):
        return WorldCollisionConfig(tensor_args=tensor_args, world_model=world,
                                    cache=cache, checker_type=CollisionCheckerType.MESH)

    checker = MountedWorld(config(world_config, {'obb': 32, 'mesh': 16}))
    solids = WorldConfig.from_dict(body_world(body_from_plate)).get_collision_check_world()
    checker._body = WorldMeshCollision(config(solids, {'obb': 3}))
    if plate_boxes is not None:
        plate = WorldConfig.from_dict(plate_world(plate_boxes)).get_collision_check_world()
        checker._plate = WorldMeshCollision(config(plate, {'obb': 2}))
        if fixed_probe:
            # Static file geometry is plate-relative. Check it once with the
            # original plate cover outside the optimizer's sphere budget.
            from curobo.geom.sdf.world import CollisionQueryBuffer
            query = tensor_args.to_device([s['center']+[s['radius']] for s in fixed_probe]).reshape(1, 1, -1, 4)
            buffer = CollisionQueryBuffer()
            buffer.update_buffer_shape(query.shape, tensor_args, checker.collision_types)
            cost = WorldMeshCollision.get_sphere_distance(
                checker, query, buffer, tensor_args.to_device([1.]), tensor_args.to_device([0.]))
            if cost.abs().amax().item() != 0:
                raise ValueError('fixed plate intersects configured obstacle world')
    return checker
