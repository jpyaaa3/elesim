"""Exercise the installed motor graph code on CUDA without starting a physical endpoint."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from .engine_patch import patched_nodes


def test_cuda_motor_write_restores_targets_and_rebinds(tmp_path_factory):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs require a CUDA device")
    methods = patched_nodes(tmp_path_factory, "genesis/engine/solvers/rigid/rigid_solver.py",
                            "def _replay_motor_write(", "_replay_motor_write")
    scope = dict(np=np, torch=torch, gs=NS(CTRL_MODE=NS(POSITION=0, FORCE=2)),
                 qd_to_torch=lambda field, *, transpose, copy: field)
    exec(methods, scope)
    write = scope["_replay_motor_write"]

    def state():
        def field(dtype=torch.float32):
            return torch.full((1, 19), -999, dtype=dtype, device="cuda")
        return NS(dofs=NS(ctrl_pos=field(), ctrl_vel=field(), ctrl_force=field(),
                          ctrl_mode=field(torch.int32)))

    solver = NS(_prescribed_view=torch.empty(1, device="cuda"), n_envs=0, n_dofs=19,
                _requires_grad=False, _subscribers=[], dyn_state=state())
    mask = (0, slice(6, 18))
    target = np.arange(12, dtype=np.float64)

    def check():
        dofs = solver.dyn_state.dofs
        # Byte comparison covers signed zero as well as dtype conversion.
        assert dofs.ctrl_pos[mask].cpu().numpy().tobytes() == target.astype(np.float32).tobytes()
        assert (dofs.ctrl_vel[mask] == 0).all()
        assert (dofs.ctrl_mode[mask] == 0).all()

    assert write(solver, mask, target, force=False)
    check()
    plan = solver._motor_pose_write
    dofs = solver.dyn_state.dofs
    dofs.ctrl_pos.fill_(99)
    dofs.ctrl_vel.fill_(1)
    assert write(solver, mask, torch.from_numpy(target), force=True)
    assert (dofs.ctrl_mode[mask] == 2).all()
    np.testing.assert_array_equal(dofs.ctrl_force[mask].cpu().numpy(), target)
    assert write(solver, mask, target, force=False)
    assert solver._motor_pose_write is plan
    check()

    for value in (1.5, 1.5, 0., -0., -0.):
        target[0] = value
        assert write(solver, mask, target, force=False)
    check()
    assert write(solver, (0, slice(3, 15)), target, force=False)
    assert solver._motor_pose_write is not plan
    with torch.cuda.stream(torch.cuda.Stream()):
        assert write(solver, mask, target, force=False)
        check()
        solver.dyn_state = state()
        assert write(solver, mask, target, force=False)
        check()
    solver._subscribers.append(object())
    assert not write(solver, mask, target, force=False)
