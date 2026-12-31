"""Preregister exact private URDF bytes, including an unchanged zero-load control."""
from pathlib import Path
import json
from ..experiments.go2_gen2_payload import compose_urdf


def calibration():
    for name, mass in (("empty",0.), ("tip300",.3), ("tip1000",1.)):
        raw, report = compose_urdf("G" if mass else "0",mass)
        yield dict(name=name,gen2_static=True,robot_xml=raw.decode(),expected=report,
                   friction=([.8,.8,.3,.55,.9,1.2] if not mass else [.8,.8]),
                   settle=320,window=100)


def held():
    from ..experiments.go2_gen2_hug import static_certificate
    q,approval=static_certificate()
    for name, mode, mass in (("hugzero","0",0.), ("hugtip","G",.3),
                             ("hugmatched","H",.3), ("hugmax","H",3.)):
        kwargs = dict(approval=approval,path_sha256=approval["path_sha256"],
                      matched_sphere=mass==.3) if mode=="H" else {}
        raw, report = compose_urdf(mode,mass,**kwargs)
        yield dict(name=name,gen2_static=True,robot_xml=raw.decode(),expected=report,
                   friction=[.8,.8],settle=len(q),window=100,
                   static_pose=q[0].tolist(),certificate=approval)


if __name__=="__main__":
    for c in [*calibration(),*held()]:
        d=Path("local/go2-gen2-1222g1")/c["name"]/"plans"
        d.mkdir(parents=True,exist_ok=True)
        (d/"d2.json").write_text(json.dumps([c],sort_keys=True,allow_nan=False))


def support_plans(*, hug=False):
    for c in (held() if hug else calibration()):
        yield dict(c, name="support"+c["name"], friction=[.8]*3, support_probe=True)


def slip_plan():
    return dict(next(calibration()),name="slip",slip_probe=True)


def moving_plans(registry):
    """Reuse the collision-screened public trajectories only for metrology."""
    from hashlib import sha256
    sources=(("first","7c7a1235ee64a0a2b459e5b8945c5bd7e014915522ab06b722927f25e39884c7"),
             ("arm","fbf20cfc9b11f47c4c2e8c6a01b1741ddc2bfeeb6c8c20936e514c620ef16ae8"))
    probes=[]
    for label,stamp in sources:
        raw=(registry/label/"plans/d2.json").read_bytes()
        if sha256(raw).hexdigest()!=stamp:
            raise ValueError("different arm path")
        for r in json.loads(raw):
            if r["name"] in ("axis-WQ","axis-WE","arm-four-quiet"):
                probes.append(dict(name=r["name"],gen2_first=label=="first",gen2_probe=r["gen2_probe"]))
    if len(probes)!=3:
        raise ValueError("missing paths")
    for c in calibration():
        yield dict(c,name="moving"+c["name"],moving_probes=probes,friction=[.8]*3,
                   modes=["restore","gravity","inverse"],tail=150)


def passive_plans(registry):
    for c in moving_plans(registry):
        yield dict(c,name=c["name"].replace("moving","passive",1),
                   modes=["inverse","viscous","friction"])


def segment_plans(registry):
    """Repeat 09, then isolate each bend on two additional public strokes."""
    first=json.loads((registry/"first/plans/d2.json").read_text())
    bends=[dict(name=c["name"],gen2_first=True,gen2_probe=c["gen2_probe"])
           for c in first if c["name"] in ("axis-SQ","axis-SE")]
    if [p["gen2_probe"]["axis"] for p in bends]!=[2,3]:
        raise ValueError("missing independent bends")
    for c in passive_plans(registry):
        yield dict(c,name=c["name"].replace("passive","segment",1),
                   moving_probes=c["moving_probes"]+bends,
                   modes=["friction","carriage","proximal"])
