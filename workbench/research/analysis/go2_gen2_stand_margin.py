"""Locate near misses and the physical constraint that prevented a stable stop."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_screen import STAND, STAND_FILE, require, digest
from .go2_gen2_public_record import frozen
from ..support.go2_gen2_criteria import criteria


def margins(r, ref):
    feet = r[:,44:56].reshape(-1,4,3)
    rot = Rotation.from_euler("xyz", r[:,4:7], degrees=True).inv().as_matrix()
    local = np.einsum("tij,tfj->tfi", rot, feet-r[:,None,1:4])
    d = np.linalg.norm(local[:,:,:2]-ref["feet"][:,:2], axis=2)
    # Dimensionless slack in fractions of the corresponding absolute threshold.
    return dict(load=r[:,10:14].min(1)/5.-1,
                foot_height=1-np.ptp(feet[:,:,2],axis=1)/.01,
                tilt=1-abs(r[:,4:6]).max(1)/np.degrees(.06),
                speed=1-np.linalg.norm(r[:,14:17],axis=1)/.02,
                angular=1-np.linalg.norm(r[:,17:20],axis=1)/.08,
                joints=1-abs(r[:,20:32]-ref["joints"]).max(1)/(np.pi/60),
                foot_xy=1-d.max(1)/.01,
                height=1-abs(r[:,3]-ref["body"][2])/.01,
                attitude=1-abs(r[:,4:6]-np.degrees(ref["rpy"][:2])).max(1))


def diagnose(r, ref, case, score):
    rules = criteria(case)
    n = case["n"]
    require(score["profile"]==rules.name and len(r)==n+rules.tail+1,"wrong horizon")
    after = r[n+1:]
    fields = margins(after,ref)
    valid = np.logical_and.reduce([
        a>0 if key in ("load","foot_height","speed","angular") else a>=0
        for key,a in fields.items()])
    np.testing.assert_array_equal(valid, after[:,9])
    info, errors = rules.stand(valid.tolist(),n)
    require(all(info[k]==score[k] for k in info),"stand adjudication changed")
    def point(i):
        k = min(fields,key=lambda name:fields[name][i])
        return dict(tick=n+1+i, limiting=k, slack=float(fields[k][i]),
                    loads_N=after[i,10:14].tolist())
    worst = int(np.argmin(np.min(list(fields.values()),axis=0)[-rules.hold:]))+rules.tail-rules.hold
    last = np.flatnonzero(~valid)
    return dict(reserve_ticks=info["final_hold"]-rules.hold, worst_required=point(worst),
                last_unready=point(int(last[-1])) if len(last) else None,
                first_stand_error=point(errors[0][0]-n-1) if errors else None)


def audit(root, trial):
    require(digest(STAND_FILE)==STAND,"changed reference")
    with np.load(STAND_FILE) as z:
        ref = dict(z)
    report = {}
    data = json.loads((root/(trial+"-credit-v2.json")).read_text())
    require(data["trial"]==trial,"wrong trial")
    for group,roles in data["records"].items():
        report[group] = {}
        for tag,rows in roles.items():
            details = {}
            for key,score in rows.items():
                p = root/("jobs-"+trial)/"optimized/work/trials/results"/(tag+"-"+key+".npz")
                require(digest(p)==score["sha256"],"wrong trace")
                with np.load(p) as z:
                    case = json.loads(str(z["case"]))
                    if score["execution"]!="finished":
                        details[key] = dict(incomplete=True,first=score["first_violation"])
                    else:
                        details[key] = diagnose(z["rows"],ref,case,score)
            done = [x for x in details.values() if not x.get("incomplete")]
            report[group][tag] = dict(details=details,finished=len(done),
                min_ticks=min((x["reserve_ticks"] for x in done),default=None),
                min_slack=min((x["worst_required"]["slack"] for x in done),default=None),
                limiting=Counter(x["worst_required"]["limiting"] for x in done))
    return report


if __name__=="__main__":
    root = Path(sys.argv[1])
    for trial in sys.argv[2:]:
        report = audit(root,trial)
        frozen(root/(trial+"-stand-margin.json"),report)
        for group,roles in report.items():
            print(trial,group,[(k,r["min_ticks"],round(r["min_slack"],4),dict(r["limiting"]))
                              for k,r in roles.items() if k=="base" or k.startswith("dr")])
