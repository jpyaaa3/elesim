import numpy as np
import pytest
from workbench.research.analysis.go2_gen2_brake_masks import onset,MASKS


@pytest.mark.parametrize("n",[478,479])
def test_phase_boundary_uses_first_nonzero_even_request(n):
    raw=np.ones((n+101,12))
    write=np.zeros((len(raw),19))
    write[n+24:,1]=1
    targets=np.zeros((len(raw),50))
    targets[:,2:14]=raw
    d=dict(robust_policy_raw=raw,write=write,robust_targets=targets,entry=n+24)
    for mask,k in zip(MASKS,[0,n-48,n,n+24],strict=True):
        first=k+k%2
        assert onset(d,n,mask)==(first,first)
    raw[:12]=0.
    targets[:12,2:14]=0.
    assert onset(d,n,"off_walk")==(0,12)
    targets[1,2]=1.
    with pytest.raises(ValueError):
        onset(d,n,"off_land")
