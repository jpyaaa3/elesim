"""Conforming zero-level extraction on a bounded, regular scalar grid."""
from __future__ import annotations

import numpy as np


class SurfaceBudgetExceeded(ValueError):
    """A mesh/grid bound was reached; geometry failures are a different error."""


_CORNERS = ((0,0,0), (1,0,0), (0,1,0), (1,1,0),
            (0,0,1), (1,0,1), (0,1,1), (1,1,1))
_TETRAHEDRA = ((0,1,3,7), (0,3,2,7), (0,2,6,7),
               (0,6,4,7), (0,4,5,7), (0,5,1,7))
# For each of the 256 corner-sign patterns, a tetrahedron with 0..4
# interior vertices emits exactly 0, 1, 2, 1 or 0 triangles.
_CUBE_TRIANGLES = np.array([
    sum((0, 1, 2, 1, 0)[sum((mask >> corner) & 1 for corner in tet)] for tet in _TETRAHEDRA)
    for mask in range(256)
], dtype=np.uint8)

MAX_TRIANGLES = 100_000


def _cube_sign_masks(negative_nodes):
    cells = np.zeros(tuple(n-1 for n in negative_nodes.shape), dtype=np.uint8)
    for bit, (x,y,z) in enumerate(_CORNERS):
        negative = negative_nodes[x:x+cells.shape[0], y:y+cells.shape[1], z:z+cells.shape[2]]
        cells |= negative.astype(np.uint8) << bit
    return cells


def triangle_count(negative_nodes):
    return int(_CUBE_TRIANGLES[_cube_sign_masks(negative_nodes)].sum())


def marching_tetrahedra(field, origin, resolution, *, max_triangles=MAX_TRIANGLES):
    """Use a face-compatible six-tetrahedron subdivision and shared edge IDs.

    A 1%-cell guard around zero prevents exact grid-node contacts and vanishing
    triangles. The caller supplies exterior boundary samples and validates the
    resulting mesh; no disconnected component is silently welded or discarded.
    """
    cells = _cube_sign_masks(field < 0)
    if _CUBE_TRIANGLES[cells].sum() > max_triangles:
        raise SurfaceBudgetExceeded('isosurface triangle budget exceeded; increase remesh_resolution_m')
    active = np.column_stack(np.nonzero((cells != 0) & (cells != 255)))
    if not len(active):
        raise ValueError('surface field has no zero-level surface')
    field = field.copy()
    epsilon = resolution*.01
    near = np.abs(field) < epsilon
    field[near] = np.where(field[near] < 0., -epsilon, epsilon)
    corner_ids = np.stack([np.ravel_multi_index((active+corner).T, field.shape)
                           for corner in _CORNERS], axis=1)
    edge_faces, outward = [], []
    values = field.ravel()
    for tetrahedron in _TETRAHEDRA:
        ids = corner_ids[:, tetrahedron]
        masks = (values[ids] < 0) @ np.array([1,2,4,8], dtype=np.uint8)
        for mask in range(1,15):
            selected = ids[masks == mask]
            if not len(selected):
                continue
            negative = [i for i in range(4) if mask & (1 << i)]
            positive = [i for i in range(4) if i not in negative]
            if len(negative) == 1:
                faces = [[(negative[0], i) for i in positive]]
            elif len(positive) == 1:
                faces = [[(positive[0], i) for i in negative]]
            else:
                a,b = negative
                c,d = positive
                faces = [[(a,c), (a,d), (b,d)], [(a,c), (b,d), (b,c)]]
            coordinates = np.stack(np.unravel_index(selected, field.shape), axis=-1)
            direction = coordinates[:,positive].mean(axis=1)-coordinates[:,negative].mean(axis=1)
            for face in faces:
                edge_faces.append(selected[:,face])
                outward.append(direction)
    endpoints, inverse = np.unique(np.sort(np.concatenate(edge_faces), axis=2).reshape(-1,2),
                                    axis=0, return_inverse=True)
    if len(endpoints) > 100_000:
        raise SurfaceBudgetExceeded('isosurface vertex budget exceeded; increase remesh_resolution_m')
    a,b = endpoints.T
    start = np.column_stack(np.unravel_index(a, field.shape))
    end = np.column_stack(np.unravel_index(b, field.shape))
    weight = values[a]/(values[a]-values[b])
    vertices = origin+(start+weight[:,None]*(end-start))*resolution
    triangles = inverse.reshape(-1,3)
    va,vb,vc = vertices[triangles].transpose(1,0,2)
    flip = np.einsum('ij,ij->i', np.cross(vb-va,vc-va), np.concatenate(outward)) < 0
    triangles[flip] = triangles[flip][:,[0,2,1]]
    return vertices, triangles
