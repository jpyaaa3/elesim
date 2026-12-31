"""Bind the verified toe259f physical controller to signed retention panels.

The old carry guard only knows earlier checkpoint names. Insert independent
retention checks before the original branches, preserving their behavior.
The original source and both field snapshots remain immutable.
"""
import ast
from hashlib import sha256

from .go2_gen2_surface_field_inventory import CARRY, SOURCES
from .go2_gen2_surface_field_source import FIELD, worker


KEEP_ROLES = "go2_gen2_surface_keep_roles.py"
ROLES_SHA = "6fad8171dc67ed151cd58701dec40dd4e08f66808236349f4510ecc0ec93f2b6"
_ROLE = b"""    if "gen2_keep_roles" in case:
        if __package__:
            from .go2_gen2_surface_keep_roles import check_role
        else:
            from go2_gen2_surface_keep_roles import check_role
        return check_role(case, label)
"""
_PANEL = b"""    if any("gen2_keep_roles" in c for c in trials):
        if __package__:
            from .go2_gen2_surface_keep_roles import check_panel
        else:
            from go2_gen2_surface_keep_roles import check_panel
        check_panel(trials)
"""


def carry(source):
    """Extend role admission only, never geometry, servo or mass limits."""
    if not isinstance(source, bytes) or sha256(source).hexdigest() != SOURCES[CARRY]:
        raise ValueError("different field assembly")
    module = ast.parse(source)
    functions = {n.name: n for n in module.body if isinstance(n, ast.FunctionDef)}
    role = functions["validate_role"].body[0]
    panel = functions["common_plant"].body[2]  # docstring, tuple conversion, mixed-mode guard
    if not isinstance(role, ast.If) or not isinstance(panel, ast.If):
        raise ValueError("changed carry admission")
    lines = source.splitlines(keepends=True)
    lines.insert(panel.lineno-1, _PANEL)
    lines.insert(role.lineno-1, _ROLE)
    result = b"".join(lines)
    compile(result, CARRY, "exec")
    return result


def trial(source):
    """Select the matching pre-boot and individual-case retention validators."""
    if not isinstance(source, bytes) or sha256(source).hexdigest() != FIELD["plain.py"]:
        raise ValueError("different field trial")
    edits = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)
             and node.module == "go2_gen2_surface_field_roles"]
    if len(edits) != 2 or {n.names[0].name for n in edits} != {"check_role", "check_panel"}:
        raise ValueError("changed trial admission")
    lines = source.splitlines(keepends=True)
    for node in edits:
        lines[node.lineno-1] = lines[node.lineno-1].replace(
            b"go2_gen2_surface_field_roles", b"go2_gen2_surface_keep_roles", 1)
    result = b"".join(lines)
    compile(result, "go2_compound_trial.py", "exec")
    return result


def sources(folder, free, *, tag="toe259f"):
    """Return only the three Python differences from the approved v9 worker."""
    if tag not in ("toe259f", "toe370", "toe413"):
        raise ValueError("unknown retention controller")
    roles = folder/KEEP_ROLES
    assembly = folder/CARRY
    if folder.is_symlink() or any(p.is_symlink() or not p.is_file() for p in (roles, assembly)):
        raise ValueError("unverified retention inputs")
    roles_data = roles.read_bytes()
    if sha256(roles_data).hexdigest() != ROLES_SHA:
        raise ValueError("unverified retention inputs")
    return {CARRY: carry(assembly.read_bytes()), "go2_compound_trial.py": trial(worker(free, tag)),
            KEEP_ROLES: roles_data}
