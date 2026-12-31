"""Fixed exposed regressions. Switch off exactly one phase after policy inference."""
import json

from .go2_gen2_screen import digest,resolve

SOURCES={
    "dev16a0":("9b12ec95aa74608b90130fece6e028c52d363aab59179c22345a48b0579e1c4a",("A-AE-right",)),
    "dev16a1":("10b2793b2e19c063f2fe1d653622bfb862d85dc26b5e8fa246c35ff6ceff4724",("A-AE-2",)),
    "dev16a2":("b406c8025e967df90ccddb73efb43aab4e01fb86990dc13f4c92067b4ae249e3",("A-DE-right","A-DQ-turn_on")),
}
MASKS=("off_walk","off_prebrake","off_decel","off_land")
TAGS=("dr226101","dr226102")


def originals(root):
    for trial,(pin,keys) in SOURCES.items():
        path=root/trial/"plans/d2.json"
        if digest(path)!=pin:
            raise ValueError("changed development plan")
        rows=json.loads(path.read_text())
        for key in keys:
            for tag in TAGS:
                c,=[r for r in rows if r["name"]==tag+"-"+key]
                if c["gen2_screen"]!=tag or "ablate" in c or c["robust"]["mode"]!="gen2":
                    raise ValueError("invalid baseline")
                yield trial,c


def plan(root):
    return [dict(c,name=mask+"-"+c["name"],ablate=mask)
            for _,c in originals(root) for mask in MASKS]


def registered(work):
    if work.name!="phase28" or json.loads((work/"plans/d2.json").read_text())!=plan(work.parent):
        raise ValueError("unregistered brake ablation")
    return resolve(work.parent/"arm16")
