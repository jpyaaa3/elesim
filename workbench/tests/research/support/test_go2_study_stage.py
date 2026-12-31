import pytest

from workbench.research.support.go2_study_stage import check_assembly


def physical(mass=4.5, x=0.):
    return {"suite":"E2", "physical":{"upper_mass_kg":mass, "com_mm":[x,0.]}}


@pytest.mark.parametrize("other", [physical(4.725), physical(x=1.), {}])
def test_reject_mixed_plant_before_gpu(other):
    with pytest.raises(ValueError):
        check_assembly([physical(),other])


def test_same_assembly_distinct_conditions():
    check_assembly([physical(),dict(physical(),key="WQ")])
    check_assembly([{"key":"WE"},{"key":"WQ"}])
