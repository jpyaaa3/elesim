import pytest
from workbench.research.support.go2_gen2_train_gate import validate,ROLES,COMMANDS,SEEDS


def test_reject_unmeasured_transport_or_restart():
    sample=dict(total=64,passed=64,responded=64,off=dict(lost=[]),base=dict(lost=[]))
    stage=dict(registration=dict(overlap=0,reserved=128),
               splits={k:{str(s):sample for s in SEEDS} for k in "AB"})
    tr={}
    for name in ("transfer20tip","transfer20hug"):
        names=[("tip-d2-"+k+"-385" if name=="transfer20tip" else "rail65-cylinder-"+k) for k in COMMANDS]
        data={t:{k:dict(execution="finished",transport=dict(bounded=True),reached=True,
                       solver_free=True,independent=True,passed=True) for k in names} for t in ROLES}
        tr[name]=dict(trial=name,public_only=True,records={"group":data})
    restart=dict(results={k:dict(passed=True,restarted_on_time=True) for k in COMMANDS})
    validate(stage,tr,restart)
    row=data["dr226101"][names[0]]
    for obj,k,v in ((row,"reached",False),(row,"passed",False),(row["transport"],"bounded",False),
                    (restart["results"]["WQ"],"restarted_on_time",False),(sample,"responded",0),
                    (sample["off"],"lost",["A-AE-right"]),(sample,"passed",61)):
        old=obj[k]
        obj[k]=v
        with pytest.raises((ValueError,RuntimeError,AssertionError)):
            validate(stage,tr,restart)
        obj[k]=old
    del data["nom226102"]
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        validate(stage,tr,restart)
