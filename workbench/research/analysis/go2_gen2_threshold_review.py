"""Diagnostic tracking sensitivity. Never supplies a motion or promotion verdict."""
from collections import Counter,defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
import json
import sys

from .go2_gen2_public_record import frozen,ROLES
from .go2_gen2_screen import require,digest
from ..support.go2_gen2_criteria import FLAT,RANDOM


def review(record):
    require(record["criteria_version"]==2 and record["profile"] in ("flat","random"),
            "not general v2 locomotion")
    rules=FLAT if record["profile"]=="flat" else RANDOM
    reasons={label for _,label in record["violations"]}
    fixed=sorted(reasons-{"tracking"})
    if not record["reached"]:
        fixed.append("missing_exposure")
    if record["execution"]!="finished" or record["fault"]:
        fixed.append("incomplete")
    if not record["independent"] or not record["solver_free"]:
        fixed.append("controller")
    error=record.get("tracking_error")
    if not fixed:
        require(error is not None and isfinite(error) and error>=0 and record["windows"],
                "no tracking evidence")
        ratios=[v for w in record["windows"] for v in w["ratios"]]
        require(ratios and all(isfinite(v) for v in ratios) and
                abs(max(abs(100-v) for v in ratios)-error)<1e-7,"wrong tracking measurement")
        require(("tracking" in reasons)==(error>rules.tolerance+1e-8),"tracking mismatch")
    require(record["passed"]==(not fixed and "tracking" not in reasons),"unexplained status")
    return dict(fixed=fixed,tracking=error,actual=record["passed"],
                shadow={str(t):bool(not fixed and error<=t+1e-8)
                        for t in sorted({10,15,rules.tolerance+2,rules.tolerance+5})},
                stand_reserve=record["final_hold"]-rules.hold if record.get("final_hold") is not None else None)


def summarize(rows):
    fixed=Counter(reason for r in rows for reason in r["fixed"])
    measured=[r["tracking"] for r in rows if r["tracking"] is not None]
    reserves=[r["stand_reserve"] for r in rows if r["stand_reserve"] is not None]
    return dict(total=len(rows),passed=sum(r["actual"] for r in rows),
                protected_reasons=dict(fixed),median_error=median(measured) if measured else None,
                max_error=max(measured,default=None),min_stand_reserve=min(reserves,default=None),
                tracking_only={k:sum(r["shadow"][k] for r in rows) for k in rows[0]["shadow"]})


def analyze(files):
    groups=defaultdict(list)
    pins={}
    details={}
    for path in files:
        data=json.loads(path.read_text())
        trial=data["trial"]
        require(trial not in pins,"duplicate batch")
        pins[trial]=digest(path)
        expected=ROLES
        if trial in ("screen36arm","screen36tip","screen36hug"):
            expected=ROLES|{"prev226101","prev226102"}
        for layer,roles in data["records"].items():
            require(set(roles)==expected and all(set(rows)==set(roles["base"]) for rows in roles.values()),
                    "missing comparison")
            for tag,rows in roles.items():
                for name,x in rows.items():
                    key=tag+"-"+name
                    require(key not in details,"duplicate scene")
                    item=review(x)
                    details[key]=item
                    groups[(x["profile"],layer,tag)].append(item)
    require(groups,"empty review")
    return dict(diagnostic_only=True,promotion=False,inputs=pins,details=details,
                summary={"/".join(k):summarize(v) for k,v in sorted(groups.items())})


if __name__=="__main__":
    report=analyze([Path(p) for p in sys.argv[2:]])
    frozen(Path(sys.argv[1]),report)
    for k,v in report["summary"].items():
        if "/dr" in k or k.endswith("/base"):
            print(k,v)
