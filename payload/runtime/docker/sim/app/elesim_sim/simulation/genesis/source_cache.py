"""Reuse Quadrants 1.3.3 source preparation during a physics scene build."""

from collections.abc import Callable
from functools import lru_cache
import os
import sys
from threading import RLock, get_ident
from types import FunctionType, SimpleNamespace


_build_lock = RLock()


def build_physics_scene(scene, *, warmup: Callable | None = None) -> None:
    from quadrants.lang import _func_base

    # Quadrants expands the same Python functions many times. Its transformer
    # mutates the AST, so only reuse the input to parsing. Limit the overrides
    # to the compiler module and keep unrelated threads on the original path.
    with _build_lock:
        owner = get_ident()
        read_source = _func_base.get_source_info_and_src
        text = _func_base.textwrap
        cached_source = lru_cache(maxsize=1024)(read_source)
        cached_fill = lru_cache(maxsize=8192)(text.fill)
        # Quadrants 1.3.3 resolves symlinks for every captured constant.
        # The installed source tree is immutable during one compilation.
        transformer = sys.modules.get("quadrants.lang.ast.ast_transformer")
        classify = getattr(transformer, "_is_quadrants_internal_file", None)
        cached_classify = lru_cache(maxsize=512)(classify) if classify is not None else None

        def internal_file(path):
            if get_ident() == owner and os.path.isabs(path):
                return cached_classify(path)
            return classify(path)

        def source(func):
            if get_ident() == owner and isinstance(func, FunctionType):
                return cached_source(func)
            return read_source(func)

        def fill(line, **kwargs):
            prepare = cached_fill if get_ident() == owner else text.fill
            return prepare(line, **kwargs)

        try:
            _func_base.get_source_info_and_src = source
            _func_base.textwrap = SimpleNamespace(fill=fill, dedent=text.dedent)
            if cached_classify is not None:
                transformer._is_quadrants_internal_file = internal_file
            scene.build()
            if warmup is not None:
                warmup(scene)
        finally:
            if cached_classify is not None:
                transformer._is_quadrants_internal_file = classify
                cached_classify.cache_clear()
            _func_base.textwrap = text
            _func_base.get_source_info_and_src = read_source
            cached_fill.cache_clear()
            cached_source.cache_clear()
