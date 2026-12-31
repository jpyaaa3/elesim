"""The public grip training and public measurement paths stay distinct."""
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_practical_worker as worker


ROOT = Path(worker.__file__).resolve().parents[1]


def test_clock_uses_real_tracking_reward_and_only_practice_contract():
    for name, pin in worker._CREDIT.items():
        folder = "support" if name == "go2_gen2_criteria.py" else "experiments"
        src = worker._pinned(ROOT/folder/name, pin)
        if name == "go2_gen2_credit_clock.py":
            code = worker._adapt(name, src)
            assert b"return practical_clock(c, rules)" in code
            assert b"surface_clock(" not in code
            assert code.split(b"def training_reward")[1] == src.split(b"def training_reward")[1]


def test_bound_role_is_verified_separately_from_inference():
    name = "go2_gen2_phase_worker.py"
    src = worker._pinned(ROOT/"experiments"/name, worker._PARENT[name])
    code = worker._adapt(name, src)
    assert b"roles.check_role" in src and b"roles." not in code
    assert b"return original(case)" in code
    assert b"path.common_plant([_original(c) for c in trials])" in code
    assert code.split(b"class HeldTrace")[1] == src.split(b"class HeldTrace")[1]


def test_plan_checked_before_binding_parent_and_duplicate_hook_fails():
    line = b'training = all("train_block" in c for c in trials)\n'
    run = worker._adapt("go2_gen2_run.py", line+b"initialize(trials)\n")
    assert run.index(b"verify_batch(trials)") < run.index(b"initialize(trials)")
    with pytest.raises(ValueError, match="ambiguous"):
        worker._adapt("go2_gen2_run.py", line*2)


def test_nominal_skips_surface_trace_without_changing_loaded_order():
    calls = [b"surface_trace = SurfaceTrace(case, robot, ab.trial_floor, mu)",
             b"surface_trace.before(k,s)", b"surface_trace.after(k)", b"evidence.update(surface_trace.export())"]
    source = b"\n".join(calls)
    result = worker._adapt("go2_compound_trial.py", source)
    assert b'if "gen2_surface" in case else None' in result
    assert result.count(b"if surface_trace is not None:") == 3
    assert [result.index(k) for k in calls] == sorted(result.index(k) for k in calls)
    with pytest.raises(ValueError, match="ambiguous"):
        worker._adapt("go2_compound_trial.py", b"\n".join(calls[:-1]))


def test_fail_closed_if_authority_or_parent_absent(tmp_path):
    with pytest.raises(ValueError, match="missing direct"):
        worker.overlay(tmp_path, ROOT, authority_pin="f"*64)
    with pytest.raises(ValueError, match="unexpected worker input"):
        worker._pinned(Path(worker.__file__), "f"*64)
