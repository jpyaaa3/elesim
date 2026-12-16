"""Reuse Quadrants 1.3.3 source preparation during a physics scene build."""

from functools import lru_cache
from threading import RLock, get_ident
from types import FunctionType, SimpleNamespace


_build_lock = RLock()


def build_physics_scene(scene) -> None:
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
            scene.build()
        finally:
            _func_base.textwrap = text
            _func_base.get_source_info_and_src = read_source
            cached_fill.cache_clear()
            cached_source.cache_clear()
