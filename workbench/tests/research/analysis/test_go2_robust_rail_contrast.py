import numpy as np

from workbench.research.analysis.go2_robust_rail_contrast import variants
from workbench.research.experiments.go2_robust_rail import FEATURES, SHAPE


def test_mask_preserves_learned_non_slide_features():
    w=np.arange(np.prod(SHAPE),dtype=float).reshape(SHAPE)
    saved=w.copy()
    variants_by_role=variants(w)
    assert FEATURES[-6:-4]==('slide_m_from_home_div_0.12','slide_mps_div_0.25')
    np.testing.assert_array_equal(variants_by_role['trained'],saved)
    saved[:,-6:-4]=0.
    np.testing.assert_array_equal(variants_by_role['masked'],saved)
