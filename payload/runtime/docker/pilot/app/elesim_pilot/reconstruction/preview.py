"""Small display geometry for an operator snapshot, in the scan's frame."""
import numpy as np


def append_cloud_points(points, published, *, remaining_views):
    # Reserve four samples for each remaining view, and spend half the
    # surplus now so the earliest observations are still easy to see.
    available = 192 - len(published)
    limit = available if remaining_views == 0 else (available - 4*remaining_views + 4)//2
    if not len(points) or limit <= 0:
        return published
    rounded = np.round(points, 4)
    _, unique = np.unique(rounded, axis=0, return_index=True)
    seen = {tuple(point) for point in published}
    fresh = [point for point in rounded[np.sort(unique)].tolist() if tuple(point) not in seen]
    if len(fresh) > limit:
        indices = np.linspace(0, len(fresh)-1, limit, dtype=int)
        fresh = [fresh[i] for i in indices]
    return published + fresh


def mesh_preview(mesh):
    vertices = mesh.vertices
    if len(mesh.triangles) <= 384 and len(vertices) <= 384:
        return dict(id=mesh.object_id, vertices=np.round(vertices, 4).tolist(),
                    triangles=mesh.triangles.tolist())

    # Cluster vertices rather than dropping arbitrary faces and leaving holes.
    low = vertices.min(axis=0)
    span = float(np.ptp(vertices, axis=0).max())
    for resolution in (16, 12, 8, 6, 4, 3, 2):
        cells = np.minimum(((vertices-low)*(resolution/span)).astype(int), resolution-1)
        _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        faces = inverse[mesh.triangles]
        distinct = (faces[:,0] != faces[:,1]) & (faces[:,0] != faces[:,2]) & (faces[:,1] != faces[:,2])
        faces = faces[distinct]
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[first]
        if not len(faces) or len(faces) > 384:
            continue
        used, indices = np.unique(faces, return_inverse=True)
        if len(used) > 384:
            continue
        centers = np.zeros((len(counts), 3))
        np.add.at(centers, inverse, vertices)
        centers /= counts[:,None]
        return dict(id=mesh.object_id, vertices=np.round(centers[used], 4).tolist(),
                    triangles=indices.reshape(-1,3).tolist())
    # A thin or sparse mesh can collapse under clustering. Preserve a
    # bounded sample of its actual faces so it still replaces the dots.
    indices = np.linspace(0, len(mesh.triangles)-1, min(128, len(mesh.triangles)), dtype=int)
    used, faces = np.unique(mesh.triangles[indices], return_inverse=True)
    return dict(id=mesh.object_id, vertices=np.round(vertices[used], 4).tolist(),
                triangles=faces.reshape(-1,3).tolist())
