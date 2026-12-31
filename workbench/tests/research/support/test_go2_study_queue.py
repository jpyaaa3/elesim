import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[3]/"research/support/go2_study_queue.sh"
EXPECTED = "c8f4e94c3de456d17575b8ae010d985cb19c429b103a05772fa476cf3b42b565"


@pytest.mark.parametrize("pins", [[EXPECTED], [], ["0"*64], [EXPECTED, EXPECTED]])
def test_recover_handover_without_reexecuting(tmp_path, pins):
    root = tmp_path/"ws/newsim/diagnostics/go2-repair-robust-1216g1"
    job = root/"gh17"
    for sub in ("plans","checks","logs","results"):
        (job/sub).mkdir(parents=True)
    plan = json.dumps([dict(name="cold")]).encode()
    (job/"plans/gh17.json").write_bytes(plan)
    (job/"checks/inputs.sha256").write_text(hashlib.sha256(plan).hexdigest()+"  plans/gh17.json\n")
    (job/"results/cold.npz").write_bytes(b"saved")
    (job/"logs/queue").write_text("END gh17 0 stamp\n")
    (job/"logs/gh17.log").write_text("CONFIG_SHA256 "+EXPECTED+"\n"+"".join(
        'TRANSFER_SETUP '+json.dumps({"/opt/elesim/config/config.yaml":s})+" cfg\n" for s in pins))
    args = dict(cwd=root, env=dict(os.environ,HOME=str(tmp_path)),capture_output=True)
    command = ["bash",str(SCRIPT),"gh17"]
    done = subprocess.run(command,**args)
    valid = pins == [EXPECTED]
    assert (done.returncode == 0) == valid
    assert (job/"logs/gh17.outputs").exists() == valid
    assert not (job/"logs/pid").exists()
    if valid:
        assert b"COLLECT gh17" in done.stdout
        assert subprocess.run(command,**args).returncode != 0
