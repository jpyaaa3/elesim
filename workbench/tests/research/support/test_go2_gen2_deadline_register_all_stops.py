"""Continuous replay may use only independently checked, non-regressing stops."""
import pytest

from workbench.research.support import go2_gen2_deadline_register_all_stops as plan


def reviews():
    def counts():
        return dict(pairs=16, new_faults=0, recovered=dict(passed=1),
                    lost={k: 0 for k in plan.pairs.FLAGS})

    return {name: dict(name=name, state="compared", reference=parent, seed=seed, promote=False,
                       study="transfer-"+panel, summary=dict(parent=counts(), off=counts()))
            for name, (parent, seed, panel) in plan.pairs.JOBS.items()}


def test_requires_evidence_and_gains_on_both_seeds():
    data = reviews()
    assert plan.eligible(data)
    for row in data.values():
        if row["seed"] == 226102:
            row["summary"]["parent"]["recovered"]["passed"] = 0
    assert not plan.eligible(data)
    data = reviews()
    data.popitem()
    assert not plan.eligible(data)


@pytest.mark.parametrize("role", ["parent", "off"])
@pytest.mark.parametrize("key", ["passed", "balance", "stand", "command", "new_faults"])
def test_no_offsetting_prior_losses(role, key):
    data = reviews()
    row = data["v2-control117521"]["summary"][role]
    if key == "new_faults":
        row[key] += 1
    else:
        row["lost"][key] += 1
    assert not plan.eligible(data)
