"""Move unstarted public 226102 panels after GPU2 admission has closed."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import subprocess
import time

from . import go2_gen2_deadline_supervisor as q

STUDIES = {
    "107020":"balance-point", "106520":"rear-m2", "106521":"rear-impact",
    "107320":"front-step", "107720":"edge-brake", "108020":"rear-guard",
    "105820":"stop-m2", "105821":"walk-m2", "105822":"stop-impact",
    "105823":"walk-impact", "106720":"heave-impact",
}
CHECK_AT = q.LIMIT[2]-3960-120+180


def load_panel(root, key, digest):
    name = "v2-control"+key
    path = root/name/"job.json"
    if path.is_symlink() or path.parent.is_symlink() or q.pin(path) != digest:
        raise ValueError("unverified registration")
    source = root.parent/name
    job = q.read(path)
    if (job["gpu"] != 2 or job["uuid"] != q.GPU[2] or job["kit"] != name
            or job["seconds"] != 3960 or job["require"] != ["v2-screen9942"]
            or job["trials"] != ["control"+key+"b"+str(i) for i in (0,1)]):
        raise ValueError("unexpected source reservation")
    q.check(source,"files.sha256",job["pin"])
    req = q.read(source/"request.json")
    if (req["seed"] != 226102 or req["board"] != 2 or req["study"] != STUDIES[key]
            or req["roles"] != ("reference" if key.startswith("1058") else "controls")
            or set(req["groups"]) != set(job["trials"])):
        raise ValueError("wrong public cohort")
    return job,req


def replacement(job, req, shell):
    old = job["kit"][3:]
    stem = "spill1082"+old
    board = 'test "$GO2_BOARD" = 2'
    if (shell.count(board) != 1 or shell.count(old) != 2
            or not all(shell.count(t)==1 for t in job["trials"])):
        raise ValueError("unknown launcher")
    new = shell.replace(board, 'test "$GO2_BOARD" = 1').replace(old,stem)
    groups = {name.replace(old,stem):batch for name,batch in req["groups"].items()}
    return "v2-"+stem, dict(req,board=1,groups=groups), new


def state(root, job, now):
    name = job["kit"]
    src = root.parent/name
    top = root.parent.with_name("go2-gen2-v2-field413")
    if (q.stopped(root,1) or q.stopped(root,2) or now >= q.LIMIT[1]-job["seconds"]-120):
        return "closed"
    if (now < CHECK_AT or q.admission(2,job["seconds"],now,100*q.GIB,job["gib"])!="expired"):
        return "early"
    if any((root/name/f).exists() for f in ("intent.json","pid.json","result.json","running.json")):
        return "original"
    if (any((src/f).exists() for f in ("run.log","run.rc","review.ok","acquisition.ok"))
            or any((top/(prefix+t)).exists() for t in job["trials"] for prefix in ("","jobs-"))):
        return "evidence"
    if q.eligible(root, job) != "ready":
        return "dependency"
    return "unstarted"


def transfer(root,key,digest,check=False):
    job,req = load_panel(root,key,digest)
    source = root.parent/job["kit"]
    name, request, script = replacement(job,req,(source/"run.sh").read_text())
    subprocess.run(["bash","-n"], input=script, text=True, check=True, timeout=5)
    if check:
        return "checked"
    status = state(root,job,time.time())
    if status != "unstarted":
        return status
    target = root.parent/name
    target.mkdir()
    q.save(target/"request.json",request,once=True)
    (target/"run.sh").write_text(script)
    marker = target/"files.sha256"
    marker.write_text("".join(f"{q.pin(target/f)}  {f}\n" for f in ("run.sh","request.json")))
    if state(root,job,time.time()) != "unstarted" or q.pin(root/job["kit"]/"job.json") != digest:
        raise ValueError("source no longer eligible")
    q.register(root,SimpleNamespace(kit=name, pin=q.pin(marker),gpu=1,priority=job["priority"],
        seconds=job["seconds"],gib=job["gib"],require=job["require"],trials=list(request["groups"])))
    return "registered"


def review(root,key):
    name="v2-spill1082control"+key
    folder=root/name
    kit=root.parent/name
    done=q.read(folder/"result.json")
    if (done["state"]!="verified" or done["code"]!=0 or done["request"]!=q.pin(folder/"job.json")):
        raise ValueError("failed transfer job")
    q.check(kit,"review.ok",done["review"])
    q.check(kit,"acquisition.ok")
    data=q.read(kit/"scores.json")
    roles={"parent"} if key.startswith("1058") else {"parent","off"}
    if (data["seed"]!=226102 or data["study"]!=STUDIES[key] or data["sealed"] or data["promote"]
            or not data["public"] or set(data["records"])!=roles):
        raise ValueError("invalid transferred cohort")
    counts={}
    for role,rows in data["records"].items():
        if len(rows)!=16 or any(r["evidence"]["gpu"]!=q.GPU[1] for r in rows.values()):
            raise ValueError("wrong board or incomplete rows")
        counts[role]=sum(x["passed"] for x in rows.values())
    return dict(scores=q.pin(kit/"scores.json"),counts=counts,paired=False)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("check","serve"))
    mode=cli.parse_args().mode
    root=Path.cwd().parent/"v2-deadline968"
    pins=q.read(Path("inputs.json"))
    if set(pins)!=set(STUDIES):
        raise ValueError("changed scope")
    if mode=="check":
        for key,h in pins.items():
            print(key,transfer(root,key,h,True))
        return
    with q.lock(Path("transfer.lock")) as fd:
        if fd is None or Path("report.json").exists():
            raise RuntimeError("already scheduled")
        state_log=dict(checked_at=CHECK_AT,outcomes={},errors={},results={},promotion=False,training=False)
        def save():
            q.save(Path("report.json"),dict(state_log,time=q.when()))
        save()
        while time.time()<CHECK_AT:
            if q.stopped(root,1) or q.stopped(root,2):
                return
            time.sleep(min(30,max(0,CHECK_AT-time.time())))
            save()
        for key,h in pins.items():
            try:
                state_log["outcomes"][key]=transfer(root,key,h)
            except Exception as exc:
                state_log["errors"][key]=repr(exc)
            save()
        pending={k for k,v in state_log["outcomes"].items() if v=="registered"}
        while pending:
            for key in pending.copy():
                if not (root/("v2-spill1082control"+key)/"result.json").exists() and time.time()<q.LIMIT[1]+90:
                    continue
                try:
                    state_log["results"][key]=review(root,key)
                except Exception as exc:
                    state_log["errors"][key]=repr(exc)
                pending.remove(key)
            save()
            if pending:
                time.sleep(25)


if __name__=="__main__":
    main()
