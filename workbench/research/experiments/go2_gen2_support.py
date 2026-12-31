"""Static arm support diagnostic using internal joint efforts only."""
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


class StaticSupport:
    def __init__(self, xml, info):
        links = list(info["links"])
        joints = {j.get("name"): j for j in ET.fromstring(xml).findall("joint")}
        tree = {}
        for j in joints.values():
            tree.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))

        def descendants(name):
            yield links.index(name)
            for child in tree.get(name, []):
                yield from descendants(child)

        self.centers = np.asarray(info["centers"])
        self.weight = np.asarray(info["mass"], float) * 9.81
        self.axes, self.pivots, self.groups, self.limits, self.slides = [], [], [], [], []
        for name in info["arm_names"]:
            j = joints[name]
            if j.get("type") not in ("prismatic", "revolute"):
                raise ValueError(name)
            group = list(descendants(j.find("child").get("link")))
            self.pivots.append(group[0])
            self.groups.append(np.isin(np.arange(len(links)), group))
            self.axes.append(np.fromstring(j.find("axis").get("xyz"), sep=" "))
            self.slides.append(j.get("type") == "prismatic")
            self.limits.append(float(j.find("limit").get("effort")))
        self.weights = np.asarray(self.groups) * self.weight
        if not np.allclose(np.linalg.norm(self.axes, axis=1), 1):
            raise ValueError("non-unit axis")

    def effort(self, xyz, wxyz):
        rot = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
        centers = xyz + np.einsum("ijk,ik->ij", rot, self.centers)
        axis = np.einsum("ijk,ik->ij", rot[self.pivots], self.axes)
        total = self.weights.sum(axis=1)
        lever = self.weights @ centers - xyz[self.pivots] * total[:, None]
        moment = lever[:, 1] * axis[:, 0] - lever[:, 0] * axis[:, 1]
        effort = np.where(self.slides, total * axis[:, 2], moment)
        if not np.all(np.isfinite(effort) & (np.abs(effort) <= self.limits)):
            raise ValueError("invalid joint effort")
        return effort
