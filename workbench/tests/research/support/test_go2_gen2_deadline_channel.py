from pathlib import Path

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_channel as channel
from workbench.research.support import go2_gen2_deadline_panels as panels


@pytest.mark.parametrize("mode", channel.IDS)
def test_channel_gate(mode):
    source = "go2_robust_actor.py"
    raw = (Path(channel.__file__).parent.parent/"experiments"/source).read_bytes()
    rows = [dict(name=f"actor-{i}", scene=i, split="screen") for i in range(16)]
    cfg = (mode, set(range(16)))
    patched = channel.overlay({source: raw}, rows, cfg)
    assert f"if ch != {channel.IDS[mode]}:".encode() in patched[source]
    rows[0]["split"] = "practical"
    with pytest.raises(ValueError):
        channel.overlay({source: raw}, rows, cfg)
    parts = np.zeros((3, 7, 12))
    parts[0, 1] = .01
    parts[0, 2] = -.02
    parts[1, 3] = .005
    raw = np.repeat(np.delete(parts,channel.IDS[mode],axis=1).sum(axis=1), 2, axis=0)[:5]
    z = dict(rl_updates=10, rl_parts=parts, robust_policy_raw=raw,
             robust_phase=np.array(["walk","walk","decel","decel","hold"]))
    channel.check_output(z, mode)
    with pytest.raises(ValueError):
        channel.check_output(dict(z,rl_updates=16), mode)
    raw[1, 0] += .001
    with pytest.raises(ValueError):
        channel.check_output(z, mode)


@pytest.mark.parametrize("study", panels.CHANNEL_STUDIES)
def test_requires_frozen_reference(study, tmp_path, monkeypatch):
    monkeypatch.setenv("GO2_BOARD","1")
    req = dict(board=1, seed=226101, study=study, roles="controls",
               groups=dict(zip(("run1","run2"), panels.PANEL_SETS[study])))
    spec = tmp_path/"request.json"
    panels.fit.store(spec, req)
    panels.fit.marks(tmp_path/"files.sha256",[spec])
    with pytest.raises(ValueError, match="unregistered"):
        panels.request(tmp_path)
