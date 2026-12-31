"""Raw motor clocks, opposite signed changes and incomplete physical observations."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_moment_response
    return go2_gen2_deadline_moment_response


def run(module, j=None, sign=1, n=100):
    x = np.zeros((n+1,59))
    x[:,0] = np.arange(n+1)
    x[:10,56:59] = [.8,0.,-.8]
    x[:,10:14] = [100.,50.,5.,6.]
    x[:,4:6] = [-2.,4.]
    x[:,17:19] = [-3.,4.]
    w = np.zeros((n,19))
    w[:,0] = 1.
    w[:10,1] = 1.
    if j is not None:
        w[j,-1] = sign*.04
        x[j+2:,12:14] += [sign,-sign]
        x[j+2:,4:6] += [.1, -sign]
        x[j+2:,17:19] += [0.,sign]
        x[j+8:,12] = 0.
        x[j+17:,4] = -8.
    stop = dict(first_local=j, release=10, torque_delta_nm=None if j is None else w[j,-12:])
    return (module.Trace(x,w,"body_envelope" if n<100 else ""),
            dict(writer=dict(first=j),stops=[stop,dict(first_local=73)]))


def traces(module, j=12, n=100):
    before, _ = run(module)
    damp, a = run(module,12,1,n)
    reverse, b = run(module,j,-1)
    return {0:before,1:damp,2:reverse},{1:a,2:b}


def test_response_uses_the_motor_clock_and_strict_support(module):
    early,middle,last = module.cohort(*traces(module))
    assert [x["ms"] for x in (early,middle,last)] == [20,80,170]
    assert early["j"] == 12 and early["release"] == 10 and early["command"] == "WE"
    assert [x.support for x in early["samples"]] == ["R","L","R"]
    assert [x.support for x in middle["samples"]] == ["R","–","R"]
    assert early["signs"] == ("↑","↓","↓","↑")
    assert middle["signs"][0] == "·" and last["signs"][2] == "·"
    assert last["samples"][1].roll == -8.
    assert "5.00,6.00 R / 6.00,5.00 L / 4.00,7.00 R" in module.line("test",early)


def test_different_first_writes_and_nonopposing_torques_stay_unpaired(module):
    separate = list(module.cohort(*traces(module,j=14)))
    assert len(separate)==6 and not any(r["opposed"] for r in separate)
    assert [s["indices"] for s in separate[::3]] == [[0,1],[0,2]]
    series,rows = traces(module)
    for key in (1,2):
        series[key].writes[12,-3] = .2
    assert all(r["signs"] is None for r in module.cohort(series,rows))
    series[2],rows[2] = run(module)
    assert all(r["indices"]==[0,1] for r in module.cohort(series,rows))
    series[1],rows[1] = run(module)
    assert not list(module.cohort(series,rows))
    series[2].states[-1,3] = .2
    with pytest.raises(ValueError,match="without a write"):
        list(module.cohort(series,rows))


def test_terminal_sample_included_later_samples_are_censored(module):
    series,rows = traces(module,n=20)
    _,mid,last = module.cohort(series,rows)
    assert mid["samples"][1].rr == 5. and mid["signs"] is not None
    assert last["samples"][1] is None and last["signs"] is None
    assert "OOB" in module.line("test",last)
    assert last["samples"][0].roll == -2. and last["samples"][2].roll == -8.
    text = module.render([(226101,"H","DQ","123",series,rows)], ["11","12"])
    assert "|226101|80|1|0|" in text and "|226101|170|0|1|" in text
    assert "|감쇠|body_envelope|20|" in text and "|v10|완주|100|" in text
    assert "|226101 H DQ 123|WE|12 (+20)|v10/감쇠/반대|20|" in text
    width = None
    for line in text.splitlines():
        if line.startswith("|"):
            width = width or line.count("|")
            assert line.count("|") == width
        else:
            width = None


def test_any_joint_difference_or_prewrite_state_mismatch_is_caught(module):
    series,rows = traces(module)
    damp = series[1]
    damp.writes[10,-6] = 1.e-15
    with pytest.raises(ValueError,match="first write"):
        list(module.cohort(series,rows))
    damp.writes[10,-6] = 0.
    damp.states[12,4] -= .01
    with pytest.raises(ValueError,match="pre-write"):
        list(module.cohort(series,rows))
    with pytest.raises(ValueError,match="clock"):
        module.Trace(damp.states[:-1],damp.writes,damp.fault)


def test_single_sign_does_not_invent_a_reverse_trial(module,tmp_path,monkeypatch):
    folder = tmp_path/"v2-frozen1233"
    folder.mkdir()
    (folder/"stage.sha256").write_bytes(b"test")
    pin = sha256(b"test").hexdigest()
    monkeypatch.setattr(module.audit.pairs,"frozen_jobs",lambda *_: ({},None,None))
    def panel(base, prefix, suffixes, *args):
        assert prefix == "2" and suffixes == ["22"]
        series,rows = traces(module)
        yield 226102,"G","AQ","123",{0:series[0],2:series[2]},{2:rows[2]}
    monkeypatch.setattr(module,"panel",panel)
    text = module.report(tmp_path,pin,"test",["22"])
    assert "|226102|반대|1|1|0|" in text and "|v10/반대|" in text
    assert "대조할 수 있는 장면이 없다" in text and "미대조" in text
    for args in ([],["12","12"],["10"]):
        with pytest.raises(ValueError,match="selection"):
            module.report(tmp_path,pin,"test",args)
    with pytest.raises(ValueError,match="changed input"):
        module.report(tmp_path,"0"*64,"test",["22"])
