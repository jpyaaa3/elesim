"""Build public counterfactuals on the 385-tick AE release before any motion training."""
from pathlib import Path
import json
import sys
from workbench.research.experiments.go2_gen2_arm import diagnose,samples
from workbench.research.experiments.go2_gen2_physics import trajectory
from workbench.research.experiments.go2_compound_domains import certify_arm
from workbench.research.experiments.go2_repair_evaluation import controller


def cases():
    paths=diagnose()['paths']
    cert=certify_arm()
    for name in ('hold','linear','roll','four'):
        for suffix,tick,point in (('quiet',None,None),('com',115,None),
                                  ('offset',115,[.15,.0,.045]),('brake',385,[.15,.0,.045])):
            for hook in ([False,True] if tick is not None else [False]):
                data=dict(paths[name],q=samples(name).tolist(),trace_substeps=hook,
                          pulse_tick=tick,point=point,arm=name)
                tag=f"arm-{name}-{suffix}"+("-trace" if hook else "")
                case=controller(dict(key="AE",n=385,tail=220,name=tag,domain="gen2-arm",
                                     arm_certificate=cert,gen2_probe=data,dynamic=True),"D2")
                trajectory(case)
                yield case


if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(list(cases()),allow_nan=False))
