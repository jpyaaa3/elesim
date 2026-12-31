"""Public diagnostic inputs only. Hold the walking command fixed across certified rail paths."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from . import go2_gen2_deadline_teacher_inputs as source
from . import go2_gen2_deadline_teacher_binding as binding
from ..experiments.go2_gen2_deadline_contract import digest
from ..analysis.go2_gen2_deadline_transfer_pairs import read, require


def crossed(control, transport, restart):
    """Keep the entire transport certificate clock and the control's command gains."""
    require(control["key"] != transport["key"] and
            control["gen2_carry"]["expected"]["model_sha256"] ==
            transport["gen2_carry"]["expected"]["model_sha256"], "different assembly or repeated path")
    donor = dict(transport, key=control["key"], scales=control["scales"],
                 name="rail-"+control["key"]+"-"+transport["key"])
    donor["scene"] = source.train.physical_id(donor)
    source.frozen.carry.validate(donor)
    row = source._row(donor,digest(transport),"H",restart)
    row["name"] = donor["name"]+"-"+restart
    row["deadline_trial"].update(group="rail",control=digest(control),path=digest(transport))
    expected = source._row(control,digest(control),"H",restart)
    changed = {k for k in row.keys()|expected.keys() if row.get(k)!=expected.get(k)}
    require(changed=={"name","scene","gen2_probe","gen2_carry","deadline_trial"}
            and source.frozen.original(row)==donor
            and np.array_equal(source.commanded(row,860),source.commanded(expected,860)),
            "unexpected change outside rail path")
    q=source.frozen._targets(donor)
    require(np.array_equal(q,source.frozen._targets(transport))
            and np.array_equal(q[0],source.frozen._targets(control)[0])
            and np.all(q[:,1:]==q[0,1:]),"not a certified pure rail exchange")
    return row


def prepare(base):
    folder = base/"v2-input975-split"
    name = f"226102-{source.train.UPDATES[3].name}.json"
    rows = read(folder/name,read(folder/"inputs.json",source.ledger.DONORS)[name])
    source.train._validate(226102,3,rows,())
    paths={r["key"]:r for r in rows}
    prior=source._donors(base)
    require(all(prior["H",k][0]==paths[k] for k in ("WQ","AQ")), "changed public reference")
    panel=[crossed(paths[key],paths[other],restart)
           for key,restart,alts in (("WQ","AE",("WE","AQ")),("AQ","WE",("WE","WQ")))
           for other in alts]
    source.frozen.carry.common_plant([source.frozen.original(r) for r in panel])
    old=read(base/"v2-frozen1206/inputs.json",source.PARENT)
    result={}
    for seed in (226101,226102):
        number=f"1206{seed-226100}0"
        parent=old["jobs"][number]
        template,actor=binding._sources(base,seed,parent)
        with TemporaryDirectory(prefix="rail-input-") as folder:
            temp=Path(folder)
            pin=binding.panels.stage(template,temp,{"rail":panel},[actor])
            role=read(temp/"role.json",pin)
            worker=temp/"worker"/binding.PHASE
            pins=binding.panels._bound_order(worker,role["pins"])
            binding._code(role["modules"],worker.read_bytes(),pins,parent)
            planned=read(temp/"plans/rail.json",pins["panels"][0])
            require(len(planned)==4 and pins["rows"]==[digest(r) for r in planned] and
                    all(entry==dict(r,name="actor-"+r["name"],robust=entry["robust"])
                        and entry["robust"]["sha256"]==binding.V10[seed]
                        for entry,r in zip(planned,panel)), "unmatched student panel")
            result[seed]=dict(pin=pin,panel=planned,worker=worker.read_bytes(),role=role)
    return result


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    args=parser.parse_args()
    for seed,item in prepare(args.base).items():
        print(seed,item["pin"],digest(item["panel"]))
