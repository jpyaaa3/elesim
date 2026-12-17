"""At the nominal nearest approach, change one FK input at a time, not the simulation."""
from pathlib import Path
import argparse

import numpy as np

from .d100_gain_report import LINKS, matrix, nearest, report, save
from .d100_clearance_causes import Geometry, CLAWS, transforms


def compare(root):
    geo = Geometry()
    pose, q, commands, measured, rows = report(root, "base")
    result = []
    for i, row in enumerate(rows):
        best = []
        for claw in CLAWS:
            target = transforms(geo.arm, commands[:,i].astype(float), claw)
            gap, tick = nearest(geo, claw, target, row["tick"]+1)[0]
            best.append((gap, tick, claw))
        gap, k, claw = min(best)
        frame = pose[k,i].astype(float)
        rot = matrix(frame[:,3:])
        inv = rot[0].T
        j = LINKS.index(claw)
        solved = np.eye(4)
        solved[:3,:3] = inv @ rot[j]
        solved[:3,3] = inv @ (frame[j,:3]-frame[0,:3])
        goal, actual = commands[k,i].astype(float), measured[k,i].astype(float)
        entry = dict(point=row["point"], tick=k, claw=claw, command_mm=gap*1000,
                     solved_mm=geo.distance(solved,claw)*1000)
        dz = abs(q[k,i,12+(claw==CLAWS[1])])
        for index, label in enumerate(("roll","b1","b2"), 1):
            entry[label+"_error_deg"] = float(np.rad2deg(actual[index]-goal[index]))
        for label, idx in (("roll",[1]),("b1",[2]),("b2",[3]),("both",[2,3]),("mean",[1,2,3])):
            hybrid = goal.copy()
            hybrid[idx] = actual[idx]
            p = transforms(geo.arm, hybrid[None], claw)[0]
            entry[label+"_mm"] = geo.distance(p,claw)*1000
        # Include the raw signed prismatic displacement, even at numerical overshoot.
        p[:3,3] += p[:3,2]*q[k,i,12+(claw==CLAWS[1])]
        entry["mean_with_claw_mm"] = geo.distance(p,claw)*1000
        entry["jaw_excursion_mm"] = float(dz*1000)
        result.append(entry)
    save(root/"attribution.csv",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    compare(parser.parse_args().root)
