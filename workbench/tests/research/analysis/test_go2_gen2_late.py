import numpy as np
import pytest

from workbench.research.analysis.go2_robust_acceptance_trials import masked_requests
from workbench.research.experiments.go2_robust_control import Intervention
from workbench.research.support.go2_gen2_screen import BLOCKS,late_cases


@pytest.mark.parametrize("role,expected",[("off_last_place",[56,58]),("off_settle",[60,62]),
                                          ("off_last_both",[56,58,60,62])])
def test_late_mask(role,expected):
    ph=np.array(["walk"]*48+["place_RL","place_FL","place_FL","place_FL","place_RL","place_RR","transfer",
                "place_FR","place_FR","place_FR","place_FR","settle","settle","settle","settle","hold","hold"])
    writes=np.zeros((len(ph),19))
    writes[48:,1]=1
    raw=np.ones((len(ph),12))
    ctl=Intervention(role,48)
    actual=raw.copy()
    for k,phase in enumerate(ph):
        ctl.observe_phase(k,writes[k,1],phase)
        if k%2==0 and ctl.suppress(k,writes[k,1]):
            actual[k:k+2]=0.
    predicted,ticks=masked_requests(raw,writes,48,role,ph)
    assert ticks.tolist()==expected
    np.testing.assert_array_equal(actual,predicted)
    with pytest.raises(ValueError):
        masked_requests(raw,writes,48,role)


def test_late_plan_coverage():
    cases=[dict(gen2_screen=role,name=role+"-turn-"+key)
           for role in [*BLOCKS,"off226101","base"] for key in ("AQ","DE","WE")]
    result=late_cases(cases)
    assert len(result)==32 and sum("ablate" not in c for c in result)==8
    with pytest.raises(ValueError):
        late_cases(cases[1:])


def test_stage_zero_keeps_registered_roles_and_rejects_substitution(tmp_path):
    from workbench.research.support.go2_gen2_ideal_plan import ideal_plan
    from workbench.research.support.go2_gen2_screen import build
    import json
    p=tmp_path/"public.json"
    p.write_text(json.dumps(ideal_plan(),indent=2)+"\n")
    weights={tag:tmp_path/(tag+".npz") for tag in BLOCKS}
    for tag,path in weights.items():
        path.write_bytes(tag.encode())
    result=build(p,weights)
    assert len({r["name"] for r in result})==224
    assert len([r for r in result if "ablate" in r])==64
    flag=tmp_path/"terminal.sha256"
    flag.write_text("x")
    with pytest.raises(ValueError):
        build(p,weights)
    p.write_text("[]")
    with pytest.raises(ValueError):
        build(p,weights)
