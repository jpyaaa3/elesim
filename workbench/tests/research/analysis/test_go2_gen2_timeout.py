"""The bench timeout is a wall-clock allowance, independent of physics."""
import json

import pytest

from workbench.research.support import go2_gen2_chain as chain
from workbench.research.support import go2_gen2_screen as registry


@pytest.mark.parametrize("size,seconds", [(112,1800),(224,4200)])
def test_screen_horizon(tmp_path,monkeypatch,size,seconds):
    plans=tmp_path/"plans"
    plans.mkdir()
    rows=[dict(gen2_screen="base",gen2_ideal=True,n=491,tail=220) for _ in range(size)]
    path=plans/"d2.json"
    path.write_text(json.dumps(rows))
    monkeypatch.setattr(chain,"ROOT",tmp_path)
    monkeypatch.setattr(registry,"resolve",lambda _: {})
    monkeypatch.setattr(registry,"build",lambda *_: rows)
    plan,=chain.paired()
    stage,=plan.stages
    assert stage.timeout_s==seconds
    assert json.loads(path.read_text())==rows
