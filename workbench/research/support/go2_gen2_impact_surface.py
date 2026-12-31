"""Sample exposed URDF collision triangles at a supplied physical pose. SI units throughout."""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


def _origin(node):
    transform = np.eye(4)
    if node is not None:
        transform[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return transform


def _region(name):
    if name.startswith("Head_"):
        return "body"
    if name in ("base", "plate", "housing"):
        return "body" if name == "base" else name
    if name[:3] in ("FR_", "FL_", "RR_", "RL_"):
        return "front_leg" if name[0] == "F" else "rear_leg"
    if name == "wedge" or name.startswith(("node", "gripper_")):
        return "arm"
    # The camera can occlude a ray but is not an arm contact target.
    return None


def _resolve(name, fixed, frames):
    transform = np.eye(4)
    seen = set()
    while name not in frames:
        if name not in fixed or name in seen:
            raise ValueError("missing live link " + name)
        seen.add(name)
        name, parent_from_child = fixed[name]
        transform = parent_from_child @ transform
    return name, transform


def _geometry(geom, root, cache):
    import trimesh
    if geom.tag == "box":
        return trimesh.creation.box(extents=np.fromstring(geom.get("size"), sep=" "))
    if geom.tag == "sphere":
        return trimesh.creation.icosphere(subdivisions=3, radius=float(geom.get("radius")))
    if geom.tag == "cylinder":
        return trimesh.creation.cylinder(radius=float(geom.get("radius")),
                                         height=float(geom.get("length")), sections=64)
    if geom.tag != "mesh":
        raise ValueError("unsupported collision geometry " + geom.tag)
    file = (root / geom.get("filename")).resolve(strict=True)
    if not file.is_relative_to(root):
        raise ValueError("mesh outside model bundle")
    if file not in cache:
        cache[file] = trimesh.load(file, force="mesh", process=False)
    mesh = cache[file].copy()
    mesh.apply_scale(np.fromstring(geom.get("scale", "1 1 1"), sep=" "))
    return mesh


def _proposals(mesh, candidates, rng, count):
    areas = mesh.area_faces[candidates]
    if not len(areas) or not np.isfinite(areas).all() or not areas.sum() > 0:
        raise ValueError("missing positive area")
    faces = rng.choice(candidates, size=count, p=areas/areas.sum())
    # The two order statistics of U[0,1] split the unit interval into
    # Dirichlet(1,1,1) barycentric weights, uniform within the triangle.
    u, v = np.sort(rng.random((count, 2)), axis=1).T
    weights = np.column_stack((u, v-u, 1-v))
    return faces, np.einsum("ni,nij->nj", weights, mesh.triangles[faces])


class Surface:
    """Build once per sampled pose. Ray direction is independent of push direction."""
    def __init__(self, urdf, links, xyz, wxyz):
        import trimesh
        path = Path(urdf).resolve(strict=True)
        robot = ElementTree.parse(path)
        n = len(links)
        xyz, wxyz = np.asarray(xyz), np.asarray(wxyz)
        if (len(set(links)) != n or xyz.shape != (n, 3) or wxyz.shape != (n, 4)
                or not np.isfinite(xyz).all()
                or not np.allclose(np.linalg.norm(wxyz, axis=1), 1., atol=1e-5)):
            raise ValueError("expected complete link-origin poses")
        matrices = np.tile(np.eye(4), (n, 1, 1))
        matrices[:, :3, :3] = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
        matrices[:, :3, 3] = xyz
        self.frames = dict(zip(links, matrices))
        fixed = {j.find("child").get("link"): (j.find("parent").get("link"), _origin(j.find("origin")))
                 for j in robot.findall("joint") if j.get("type") == "fixed"}
        pieces, owners, sources, regions = [], [], [], []
        cache = {}
        for link in robot.findall("link"):
            name = link.get("name")
            for collision in link.findall("collision"):
                owner, offset = _resolve(name, fixed, self.frames)
                geom, = collision.findall("geometry/*")
                mesh = _geometry(geom, path.parent, cache)
                mesh.apply_transform(self.frames[owner] @ offset @ _origin(collision.find("origin")))
                pieces.append(mesh)
                owners.extend([str(owner)] * len(mesh.faces))
                sources.extend([name] * len(mesh.faces))
                regions.extend([_region(name)] * len(mesh.faces))
        self.mesh = trimesh.util.concatenate(pieces)
        self.owners, self.sources = owners, sources
        self.regions = np.asarray(regions, dtype=object)
        self.radius = 1.1 * np.linalg.norm(self.mesh.extents)

    def sample(self, region, rng, floor_z=0., *, side=None):
        """Reject occluded proposals. Never substitute the occluding triangle."""
        candidates = np.flatnonzero(self.regions == region)
        if not len(candidates) or region is None or side not in (None, "left", "right"):
            raise ValueError("unknown surface region or side")
        base = self.frames["base"]
        faces, points = _proposals(self.mesh, candidates, rng, 512)
        for face, point in zip(faces, points):
            lateral = base[:3, 1] @ (point-base[:3, 3])
            if side is not None and (lateral if side == "left" else -lateral) <= 0:
                continue
            vector = self.mesh.face_normals[face]
            if self.sources[face].endswith("_foot") and vector[2] <= 0:
                continue
            origin = point + self.radius*vector
            if not min(point[2], origin[2]) > floor_z:
                continue
            hit = self.first_hit(origin, -vector)
            if hit is None or hit[0] != face or np.linalg.norm(hit[1]-point) > 1e-6:
                continue
            owner = self.owners[face]
            frame = self.frames[owner]
            local = frame[:3, :3].T @ (point - frame[:3, 3])
            return dict(region=region, link=owner, point_local_m=local.tolist(),
                        collision=self.sources[face], face=int(face), point_world_m=point.tolist(),
                        outward_local=(frame[:3, :3].T @ vector).tolist(),
                        ray_origin_m=origin.tolist())
        raise ValueError("no exposed surface hit")

    def first_hit(self, origin, vector):
        # Reject boxes by axis before the triangle test. A long diagonal ray's
        # enclosing box alone would include much of the assembly.
        boxes = self.mesh.triangles
        if not hasattr(self, "_bounds"):
            self._bounds = (boxes.min(axis=1), boxes.max(axis=1))
        lower, upper = self._bounds
        near = np.zeros(len(boxes))
        far = np.full(len(boxes), np.inf)
        for axis, delta in enumerate(vector):
            if abs(delta) < 1e-14:
                far[(origin[axis] < lower[:, axis]) | (origin[axis] > upper[:, axis])] = -1.
                continue
            lo, hi = (lower, upper) if delta > 0 else (upper, lower)
            near = np.maximum(near, (lo[:, axis] - origin[axis])/delta)
            far = np.minimum(far, (hi[:, axis] - origin[axis])/delta)
        indices = np.flatnonzero(near <= far+1e-10)
        if not len(indices):
            return None
        a, b, c = boxes[indices].transpose(1, 0, 2)
        h = np.cross(vector, c-a)
        det = np.einsum("ij,ij->i", b-a, h)
        inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det)>1e-15)
        d = origin-a
        q = np.cross(d, b-a)
        u = inv * np.einsum("ij,ij->i", d, h)
        v = inv * np.einsum("ij,j->i", q, vector)
        t = inv * np.einsum("ij,ij->i", c-a, q)
        hits = np.flatnonzero((t > 0) & (u >= 0) & (v >= 0) & (u+v <= 1))
        if not len(hits):
            return None
        i = hits[t[hits].argmin()]
        return int(indices[i]), origin + vector*t[i]

    def exposure(self, event, floor_z=0.):
        """Recast the registered approach ray at impact onset in the live link frame."""
        if event.link not in self.frames:
            raise ValueError("impact owner missing")
        frame = self.frames[event.link]
        direction = frame[:3, :3] @ np.asarray(event.outward_local, dtype=float)
        target = frame[:3, :3] @ np.asarray(event.point_local_m, dtype=float) + frame[:3, 3]
        if not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction), 1.):
            raise ValueError("invalid exposure ray")
        origin = target + self.radius * direction
        if not min(target[2], origin[2]) > floor_z:
            raise ValueError("ray below floor")
        hit = self.first_hit(origin, -direction)
        if hit is None:
            raise ValueError("missed registered surface")
        face, point = hit
        if (self.owners[face] != event.link or self.regions[face] != event.region
                or np.linalg.norm(point-target) > 1e-6):
            raise ValueError("occluded or mismatched impact surface")
        if self.sources[face].endswith("_foot") and self.mesh.face_normals[face, 2] <= 0:
            raise ValueError("foot underside")
        if not np.allclose(self.mesh.face_normals[face], direction, atol=1e-6, rtol=0):
            raise ValueError("wrong collision normal")
        return dict(collision=self.sources[face], face=face, point_world_m=point.tolist())
