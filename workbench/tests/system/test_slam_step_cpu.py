"""Guard the CPU-only device experiment and restoration on Sim failures."""
from types import SimpleNamespace

import pytest

from workbench.tests.system.measure_slam_step import _native_cpu_loop


class _Torch:
    def __init__(self, default="cpu", implicit="cpu"):
        self.current = default
        self.implicit = implicit
        self.calls = []

    device = staticmethod(str)

    def get_default_device(self):
        return self.current

    def set_default_device(self, value):
        self.current = value
        self.calls.append(value)

    def empty(self, size):
        assert size == 0
        return SimpleNamespace(device=self.current or self.implicit)


@pytest.mark.parametrize("fault", [False, True])
def test_loop_scopes_cpu_override_to_runtime(fault):
    torch = _Torch()
    runtime = object()

    def run(owner):
        assert owner is runtime and torch.current is None
        if fault:
            raise LookupError("Sim failed")
        return 32

    loop = _native_cpu_loop(run, torch)
    if fault:
        with pytest.raises(LookupError, match="Sim failed"):
            loop(runtime)
    else:
        assert loop(runtime) == 32
    assert torch.calls == [None, "cpu"] and torch.current == "cpu"


def test_gpu_rejected_before_run():
    torch = _Torch("cuda")
    with pytest.raises(RuntimeError, match="CPU default"):
        _native_cpu_loop(pytest.fail, torch)(None)
    assert not torch.calls


def test_unexpected_implicit_device_restores_explicit_cpu():
    torch = _Torch(implicit="cuda")
    with pytest.raises(RuntimeError, match="off CPU"):
        _native_cpu_loop(pytest.fail, torch)(None)
    assert torch.calls == [None, "cpu"]
