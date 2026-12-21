"""Read the exact release patch in the developer environment without initializing Genesis."""
import ast
from importlib.metadata import distribution
from importlib.resources import files
import subprocess


def patched_nodes(tmp_path_factory, path, marker, *names):
    source = distribution("genesis-world").locate_file(path).read_text()
    if marker not in source:
        patch = files("elesim_sim") / "simulation" / "genesis" / "rigid_substeps.patch"
        header = f"--- {path}\n+++ {path}\n"
        body = patch.read_text().split(header, 1)[1].split("\n--- ", 1)[0].removesuffix("\n") + "\n"
        root = tmp_path_factory.mktemp("engine")
        (root / path).parent.mkdir(parents=True)
        (root / path).write_text(source)
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p0"],
                       cwd=root, input=header + body, text=True, check=True)
        source = (root / path).read_text()
    definitions = [node for node in ast.walk(ast.parse(source))
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert len(definitions) == len(names)
    return compile(ast.Module(body=definitions, type_ignores=[]), path, "exec")
