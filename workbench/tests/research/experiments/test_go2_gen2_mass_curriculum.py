from copy import deepcopy
import numpy as np
import pytest

from workbench.research.support.go2_gen2_mass_curriculum import lighter, training_inputs
from workbench.research.support.go2_gen2_carry_plan import panels, rail_panels


@pytest.fixture(scope="module")
def inputs():
    return dict(panels()), dict(rail_panels())


@pytest.mark.parametrize("key", ("tip", "matched", "cylinder"))
@pytest.mark.parametrize("depth", (1, 2))
def test_only_inertials_change(inputs, key, depth):
    for group in inputs:
        src = group[key][0]
        baseline = deepcopy(src)
        scaled = lighter(src, depth)
        assert src == baseline
        old, new = baseline.pop("gen2_carry"), scaled.pop("gen2_carry")
        assert baseline == scaled and old["certificate"] == new["certificate"]
        assert old["static_pose"] == new["static_pose"]
        assert old["robot_xml"] != new["robot_xml"]
        a, b = (x["expected"]["payload"] for x in (old, new))
        assert a["center_m"] == b["center_m"]
        assert a["mass_kg"] == b["mass_kg"] * 2**depth
        np.testing.assert_allclose(a["inertia_kg_m2"], np.array(b["inertia_kg_m2"]) * 2**depth,
                                   rtol=1e-12, atol=0)


def test_no_third_subdivision_or_altered_source(inputs, tmp_path):
    c = deepcopy(inputs[0]["tip"][0])
    for depth in (0, 3, True, 1.5):
        with pytest.raises(ValueError):
            lighter(c, depth)
    with pytest.raises(ValueError):
        lighter(inputs[0]["empty"][0], 1)
    c["gen2_carry"]["robot_xml"] += " "
    with pytest.raises(ValueError, match="starting geometry"):
        lighter(c, 1)
    (tmp_path/"226101-cylinder.json").write_text("[]")
    with pytest.raises(ValueError, match="training source"):
        list(training_inputs(tmp_path, 1))
