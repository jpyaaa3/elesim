"""Strict separating-plane certificates for the installed arm collision meshes."""
from hashlib import sha256
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .manual_collision import ArmClearanceViolation


class HugMesh:
    def __init__(self, arm):
        self.arm = arm
        root = arm.model_dir.parents[1] / "assemblies" / arm.model_dir.name

        def checked(name):
            data = (root / name).read_bytes()
            if sha256(data).hexdigest() != arm.source_hashes[name]:
                raise ValueError(f"Hug mesh digest mismatch for {name}")
            return data

        robot = ET.fromstring(checked("arm.urdf"))
        self.vertices, self.axes, self.radius = {}, {}, {}
        for name in arm.names:
            link = robot.find(f"link[@name='{name}']")
            collision, = link.findall("collision")
            origin = collision.find("origin")
            mesh = collision.find("geometry/mesh")
            if (origin.attrib != {"xyz": "0 0 0", "rpy": "0 0 0"} or mesh.get("scale") is not None):
                raise ValueError("Unsupported Hug collision mesh transform")
            lines = checked(mesh.attrib["filename"]).splitlines()
            vertices = np.array([line.split()[1:] for line in lines if line.split()[:1] == [b'v']], float)
            if name.startswith("gripper_claw_"):
                joint, = [j for j in robot.findall("joint") if j.find("child").get("link") == name]
                if joint.get("type") != "prismatic" or joint.find("axis").get("xyz") != "0 0 1":
                    raise ValueError("Unsupported claw axis")
                limits = joint.find("limit")
                vertices = np.vstack([vertices + [0, 0, float(limits.get(end))] for end in ("lower", "upper")])
            # Extreme vertices enclose every triangle and the whole claw stroke.
            hull = ConvexHull(vertices)
            self.vertices[name] = vertices[hull.vertices]
            self.axes[name] = np.unique(hull.equations[:, :3].round(9), axis=0)
            self.radius[name] = np.linalg.norm(vertices, axis=1).max()
        self.axis_skew = [np.cross(j["axis"] * j["multiplier"], np.eye(3)).T
                          for j in arm.joints]
        self.chains = []
        for a, b in arm.pairs:
            common = set(arm.ancestry[a]) & set(arm.ancestry[b])
            self.chains.append(tuple((n, tuple(i for i in arm.ancestry[n] if i not in common)) for n in (a, b)))

    def _envelope(self, name, chain, q, width):
        # Common rigid motions cancel. Propagate the first derivative in the
        # last common link frame and bound the Taylor remainder of each offset.
        rot, pos = np.eye(3), np.zeros(3)
        dr, dp = np.zeros((4, 3, 3)), np.zeros((4, 3))
        angular = remainder = 0.
        for k in chain:
            j = self.arm.joints[k]
            r, p = j["t"][:3, :3], j["t"][:3, 3]
            pos += rot @ p
            dp += dr @ p
            remainder += .5 * angular**2 * np.linalg.norm(p)
            rot, dr = rot @ r, dr @ r
            i = j["index"]
            if i is None:
                continue
            axis = j["axis"] * j["multiplier"]
            value = axis*q[i] + j["axis"]*j["offset"]
            if j["kind"] == "prismatic":
                if angular:
                    raise ValueError("Unsupported moving slide frame")
                pos += rot @ value
                dp[i] += rot @ axis
            elif j["kind"] == "revolute":
                r = Rotation.from_rotvec(value).as_matrix()
                rot, dr = rot @ r, dr @ r
                dr[i] += rot @ self.axis_skew[k]
                angular += np.linalg.norm(axis)*width[i]
            else:
                raise ValueError("Unsupported Hug joint")
        # Along any ray in the joint box the product of rotations has
        # second derivative norm <= (sum of individual angular speeds)^2.
        remainder += .5 * angular**2 * self.radius[name]
        v = self.vertices[name]
        center = v @ rot.T + pos
        delta = (v @ dr.transpose(0, 2, 1) + dp[:, None, :]) * width[:, None, None]
        return center, delta, remainder, self.axes[name] @ rot.T

    @staticmethod
    def _separate(left, right):
        a, da, ea, na = left
        b, db, eb, nb = right
        slack = ea + eb + 1e-9
        for axes in (np.eye(3), na.T, nb.T):
            x, y = a @ axes, b @ axes
            rx, ry = abs(da @ axes).sum(0), abs(db @ axes).sum(0)
            if (np.any((x-rx).min(0) > (y+ry).max(0) + slack)
                    or np.any((y-ry).min(0) > (x+rx).max(0) + slack)):
                return True
        return False

    def require(self, q, half, pairs, deadline):
        pending = [(q, half, pairs)]
        for _ in range(128):
            if not pending:
                return
            mid, width, indices = pending.pop()
            cache, unresolved = {}, []
            for index in indices:
                if time.monotonic() >= deadline:
                    break
                left, right = self.chains[index]
                for key in (left, right):
                    if key not in cache:
                        cache[key] = self._envelope(*key, mid, width)
                if not self._separate(cache[left], cache[right]):
                    unresolved.append(index)
            else:
                if not unresolved:
                    continue
                axis = np.argmax(np.max(self.arm.pair_lipschitz[unresolved] * width, axis=0))
                if width[axis] > 1e-8:
                    child = width.copy()
                    child[axis] *= .5
                    offset = np.zeros(4)
                    offset[axis] = child[axis]
                    pending.extend(((mid-offset, child, unresolved), (mid+offset, child, unresolved)))
                    continue
            break
        a, b = self.arm.pairs[unresolved[0] if unresolved else index]
        raise ArmClearanceViolation(f"manual arm path blocked: mesh separation unproven for {a} and {b}", q)
