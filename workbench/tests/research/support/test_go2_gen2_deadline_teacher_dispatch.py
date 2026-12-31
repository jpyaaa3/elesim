"""Public pilot retry never spends another rollout on a captured student."""
import subprocess

from workbench.research.support import go2_gen2_deadline_teacher_dispatch as d
from workbench.research.support import go2_gen2_deadline_teacher_register as register


def test_teacher_resume_inventory():
    tasks = {}
    for tag in register.TAGS:
        spec = d.spec(tag)
        assert spec["gpu"] == 1 and not spec["training"] and not spec["promote"]
        assert not tasks.keys() & spec["tasks"].keys()
        tasks.update(spec["tasks"])
        assert bool(spec["retained_state"]) == (tag[0] == "1")
        assert spec["d2_study"] == (1234 if tag[0] == "1" else d.STUDY)
        if tag[-1] == "1":
            assert spec["require"] == d.spec(tag[:-1]+"0")["kit"]
        elif tag[0] == "2":
            assert spec["require"] == d.spec("1"+tag[1:])["kit"]
    assert {p for p in tasks if "d2" in p} == {"teacher12352d2g","teacher12352d2h"}
    assert len(tasks) == 18
    assert sorted(tasks.values()).count("plans/ag0.json") == 2


def test_launcher_reports_failure_in_unit_directory(tmp_path):
    kit = tmp_path/"unit"
    kit.mkdir()
    trap, = [line for line in register.launcher("a"*64).splitlines() if line.strip().startswith("trap ")]
    run = subprocess.run(["bash","-c",'kit="$PWD"\n'+trap+'\ncd ..\nexit 7'],cwd=kit)
    assert run.returncode == 7 and (kit/"run.rc").read_text().strip() == "7"
    assert not (tmp_path/"run.rc").exists()
