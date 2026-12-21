"""Quadrants source reuse is confined to a single physics build."""

from concurrent.futures import ThreadPoolExecutor
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from elesim_sim.simulation.genesis.source_cache import build_physics_scene


@pytest.fixture
def compiler(monkeypatch):
    text = SimpleNamespace(fill=Mock(wraps=textwrap.fill), dedent=textwrap.dedent)
    read = Mock(side_effect=lambda fn: (fn.__name__, ["    return 1"]))
    module = SimpleNamespace(textwrap=text, get_source_info_and_src=read)
    lang = SimpleNamespace(_func_base=module)
    monkeypatch.setitem(sys.modules, "quadrants", SimpleNamespace(lang=lang))
    monkeypatch.setitem(sys.modules, "quadrants.lang", lang)
    return module, read, text


def test_reuse_only_inside_one_build(compiler):
    module, read, text = compiler

    def first():
        return 1

    def second():
        return 1

    def build():
        for func in (first, first, second, second):
            name, lines = module.get_source_info_and_src(func)
            assert name == func.__name__
            assert module.textwrap.fill(lines[0], tabsize=4, width=9999) == "    return 1"
            assert module.textwrap.dedent(lines[0]) == "return 1"
        assert module.textwrap.fill(lines[0], width=8) == textwrap.fill(lines[0], width=8)

    for count in (1, 2):
        build_physics_scene(SimpleNamespace(build=build))
        assert read.call_count == text.fill.call_count == 2 * count
        assert module.get_source_info_and_src is read
        assert module.textwrap is text


@pytest.mark.parametrize("failed", [False, True])
def test_warmup_shares_only_build_thread_source_and_absolute_paths(compiler, monkeypatch, failed):
    module, read, text = compiler
    classify = Mock(side_effect=lambda path: path == "/qd/internal.py")
    transformer = SimpleNamespace(_is_quadrants_internal_file=classify)
    monkeypatch.setitem(sys.modules, "quadrants.lang.ast.ast_transformer", transformer)

    def build():
        module.get_source_info_and_src(build)
        check = transformer._is_quadrants_internal_file
        assert check("/qd/internal.py")
        assert not check("/app/kernel.py")
        assert not check("relative.py")

    scene = SimpleNamespace(build=build)

    def warmup(target):
        assert target is scene
        build()
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(build).result()
        if failed:
            raise RuntimeError("warmup failed")

    if failed:
        with pytest.raises(RuntimeError, match="warmup failed"):
            build_physics_scene(scene, warmup=warmup)
    else:
        build_physics_scene(scene, warmup=warmup)
    assert read.call_count == 2
    assert classify.call_count == 7
    assert transformer._is_quadrants_internal_file is classify
    assert module.get_source_info_and_src is read
    assert module.textwrap is text


def test_failure_restores_bindings_and_other_threads_bypass_cache(compiler):
    module, read, text = compiler

    def prepare():
        module.get_source_info_and_src(prepare)
        module.textwrap.fill("line")

    def build():
        prepare()
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(prepare).result()
        prepare()
        raise RuntimeError("build failed")

    with pytest.raises(RuntimeError, match="build failed"):
        build_physics_scene(SimpleNamespace(build=build))
    assert module.get_source_info_and_src is read
    assert module.textwrap is text
    assert read.call_count == text.fill.call_count == 2


@pytest.mark.parametrize("failed", [False, True])
def test_moving_arm_warmup_restores_solver_and_scene(failed):
    from elesim_sim.runtime import _warm_ideal_substeps

    class Solver:
        n_envs = 0
        _enable_collision = True
        _disable_constraint = _enable_mujoco_compatibility = False

        def substep(self, frame):
            return frame

    rigid = Solver()

    def step():
        assert "substep" in vars(rigid)
        assert rigid.substep(2) == 2
        if failed:
            raise RuntimeError("compile")

    sim = SimpleNamespace(rigid_solver=rigid, _rigid_only=True, _requires_grad=False,
                          substeps=4, step=Mock(side_effect=step))
    scene = SimpleNamespace(sim=sim, reset=Mock())
    if failed:
        with pytest.raises(RuntimeError, match="compile"):
            _warm_ideal_substeps(scene)
    else:
        _warm_ideal_substeps(scene)
    sim.step.assert_called_once()
    scene.reset.assert_called_once()
    assert "substep" not in vars(rigid)
    hook = rigid.substep = Mock()
    _warm_ideal_substeps(scene)
    assert rigid.substep is hook
    sim.step.assert_called_once()
