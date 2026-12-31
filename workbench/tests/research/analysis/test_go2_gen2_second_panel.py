"""Independent pairing checks for the unsealed stage-two panel."""
import pytest

from workbench.research.support.go2_gen2_stage_two import expand, SEEDS
from workbench.research.experiments.go2_gen2_carry import validate_role
from workbench.research.analysis.go2_gen2_transport import arm_evidence


def test_panel_uses_current_off_and_prior_dr(tmp_path):
    paths={}
    for seed in SEEDS:
        for role in ("dr","nom","prev"):
            name=f"dr{seed}-v3" if role=="prev" else f"{role}{seed}-v9"
            path=tmp_path/(name+".npz")
            path.write_bytes(name.encode())
            paths[role+str(seed)]=str(path)
    cases=expand([dict(name="trial",n=410)],paths)
    by_role={c["gen2_screen"]:c for c in cases}
    assert len(by_role)==len(cases)==9
    for tag,c in by_role.items():
        validate_role(c,tag)
        assert c["n"]==410
    for seed in SEEDS:
        off=by_role[f"off{seed}"]
        assert off["ablate"]=="off" and off["robust"]==by_role[f"dr{seed}"]["robust"]
        prev=by_role[f"prev{seed}"]
        with pytest.raises(ValueError):
            validate_role(dict(prev,gen2_stage_two=False),prev["gen2_screen"])
        with pytest.raises(ValueError):
            validate_role(dict(prev,robust=off["robust"]),prev["gen2_screen"])
    paths.pop("prev226101")
    with pytest.raises(ValueError):
        expand([dict(name="trial")],paths)


def test_arm_truncation_never_credits_exposure():
    assert not arm_evidence(dict(fault="body_envelope"),{},None)["bounded"]
    assert not arm_evidence(dict(fault="",write=[]),dict(n=410,tail=300),None)["bounded"]
