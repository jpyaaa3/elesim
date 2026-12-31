from workbench.research.support import go2_gen2_deadline_batch as batch


def test_registration_error_and_timeout_do_not_hide_peers(tmp_path, monkeypatch):
    cwd = tmp_path/"frozen"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    root = tmp_path/"v2-deadline968"
    root.mkdir()
    plan = tmp_path/"plan.py"
    plan.write_text("""import sys, time
if sys.argv[-1] == '10': sys.exit(7)
if sys.argv[-1] == '11': time.sleep(10)
from pathlib import Path
Path('../last').touch()
""")
    results = batch.submit(plan, {"10":"v2-first", "11":"v2-slow", "12":"v2-last"}, timeout=.5)
    assert (tmp_path/"last").exists()
    assert len(results) == 3
    assert all(x["state"] == "registration_error" for x in results.values())


def test_existing_receipt_never_resubmitted(tmp_path, monkeypatch):
    cwd = tmp_path/"frozen"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    folder = tmp_path/"v2-deadline968/v2-active"
    folder.mkdir(parents=True)
    (folder/"job.json").write_text("{")
    monkeypatch.setattr(batch.subprocess, "run", lambda *a, **kw: 1/0)
    assert batch.submit(None, {"10":"v2-active"})["v2-active"]["state"] == "registration_error"
