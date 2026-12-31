"""Identify the actual device and solver code without starting a walking trial."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected a single reserved GPU")
    x = torch.arange(17, dtype=torch.float64, device="cuda")
    if (x @ x).item() != 1496:
        raise RuntimeError("CUDA arithmetic")
    sim, genesis, qd = [Path(importlib.util.find_spec(k).origin).parent
                        for k in ("elesim_sim", "genesis", "quadrants")]
    files = [sim / "runtime.py", sim / "control_state.py", genesis / "engine/simulator.py",
             genesis / "engine/solvers/rigid/rigid_solver.py",
             qd / "lang/kernel_impl.py", next((qd / "_lib/core").glob("quadrants_python*.so"))]
    replay = qd / "lang/_rigid_replay.py"
    if replay.exists():
        files.append(replay)
    result = dict(scope="device and code identity only", gpu=os.environ["ELESIM_BENCH_GPU"],
                  name=torch.cuda.get_device_name(), replay=replay.exists(),
                  packages={k: importlib.metadata.version(k) for k in ("genesis-world","quadrants","torch")},
                  files={str(p):digest(p) for p in files}, runtime=digest(files[0]),
                  accepted=digest(files[0]) == sys.argv[2])
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
