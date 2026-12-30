"""Verify the four planning axes and five equal rotations per bend."""
import xml.etree.ElementTree as ET


def planning_joints(path, axes):
    joints = ET.parse(path).findall("joint")
    independent = [j.get("name") for j in joints
                   if j.get("type") != "fixed" and j.find("mimic") is None]
    if independent != list(axes) or len(independent) != 4:
        raise ValueError("expected Linear, Roll and two independent bend drivers")
    by_child = {j.find("child").get("link"): j for j in joints}
    for i in range(10):
        joint = by_child.get(f"node{i}")
        if joint is None or joint.get("type") != "revolute":
            raise ValueError(f"missing bend joint at node{i}")
        master = axes[2+i//5]
        mimic = joint.find("mimic")
        if i%5 == 0:
            valid = joint.get("name") == master and mimic is None
        else:
            valid = (mimic is not None and mimic.get("joint") == master
                     and float(mimic.get("multiplier","1")) == 1.
                     and float(mimic.get("offset","0")) == 0.)
        if not valid:
            raise ValueError(f"invalid equal-angle gear mapping at node{i}")
    return joints
