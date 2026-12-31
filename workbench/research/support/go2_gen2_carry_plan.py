"""Unsealed constant-hold transport metrology at the second curriculum level."""
from .go2_gen2_ideal_plan import ideal_plan
from ..experiments.go2_gen2_hug import static_certificate
from ..experiments.go2_gen2_payload import compose_urdf
from ..experiments.go2_gen2_carry import validate


def panels(*, sphere_kg=.25):
    # Same rigid configuration, start, release and motor authority in every mass group.
    if sphere_kg not in (.25, .125, .0625):
        raise ValueError("only the full mass and two registered half steps")
    cases = [c for c in ideal_plan() if c["n"] == 385]
    ticks = 180 + 385 + 300 + 1
    path, cert = static_certificate(ticks=ticks)
    for key, mode, mass in (("empty", "0", 0.), ("tip", "G", sphere_kg),
                             ("matched", "H", sphere_kg), ("cylinder", "H", .5)):
        kwargs = (dict(approval=cert, path_sha256=cert["path_sha256"], matched_sphere=key=="matched")
                  if mode == "H" else {})
        raw, expected = compose_urdf(mode,mass,**kwargs)
        plant = dict(static_pose=path[0].tolist(), certificate=cert, expected=expected,
                     robot_xml=raw.decode())
        plan = [dict(c, tail=300, name=key+"-"+c["name"], gen2_walk_support="gravity",
                     gen2_terminal="angular135", gen2_carry=plant) for c in cases]
        for case in plan:
            validate(case)
        yield key, plan


def rail_panels(span_mm=65, half_ticks=200, *, tip_kg=.25, cylinder_kg=.5, release=420):
    """Unsealed moving-load counterparts with an explicit release tick."""
    from ..experiments.go2_compound_domains import certify_arm
    from ..experiments.go2_gen2_linear_load import rail_certificate
    from ..experiments.go2_repair_evaluation import controller
    from ..experiments.go2_robust_factor_design import COMMANDS
    if not (0 < tip_kg <= .25 and 0 < cylinder_kg <= .5):
        raise ValueError("stage-two load bounds")
    q, cert = rail_certificate(span_mm,half_ticks,release=release)
    arm = certify_arm()
    probe = dict(cert["rail"]["checks"],q=q[181:182+2*half_ticks].tolist(),
                 half_ticks=half_ticks,axis=0,trace_substeps=False,pulse_tick=None,point=None,arm="axis")
    for key,mode,mass in (("empty","0",0.),("tip","G",tip_kg),("matched","H",tip_kg),("cylinder","H",cylinder_kg)):
        args = dict(approval=cert,path_sha256=cert["path_sha256"],matched_sphere=key=="matched") if mode=="H" else {}
        raw,expected=compose_urdf(mode,mass,**args)
        plant=dict(static_pose=q[0].tolist(),certificate=cert,expected=expected,robot_xml=raw.decode())
        plan=[]
        for direction in COMMANDS:
            case=controller(dict(name=f"rail{span_mm}-{key}-{direction}",key=direction,n=release,tail=300,
                                 gen2_first=True,gen2_terminal="angular135",gen2_carry=plant,
                                 arm_diagnostics=True,gen2_dynamic_support="carriage",gen2_probe=probe,
                                 domain="gen2-arm",dynamic=True,release_arm_servo=True,arm_certificate=arm),"D2")
            validate(case)
            plan.append(case)
        yield key,plan


def light_hold(release=420,mass=.05):
    """Stage-two low-mass boundary. The nominal twin uses unloaded Home."""
    path,cert=static_certificate(ticks=180+release+300+1)
    raw,expected=compose_urdf("H",mass,approval=cert,path_sha256=cert["path_sha256"])
    plant=dict(static_pose=path[0].tolist(),certificate=cert,expected=expected,robot_xml=raw.decode())
    group=[dict(c,n=release,tail=300,name="open-hold-"+c["key"],gen2_walk_support="gravity",
                gen2_terminal="angular135",gen2_carry=plant) for c in ideal_plan() if c["n"]==385]
    for c in group:
        validate(c)
    return group
