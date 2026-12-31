#!/usr/bin/env python3
"""Install the EleSim operator client and Codex skill from one GitHub revision."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

REPO = "jpyaaa3/elesim"
FILES = ("tools/elesim-ctl", "tools/sim_operator.py", "skills/elesim/SKILL.md",
         "skills/elesim/scripts/local_config.py")


def main():
    home = Path.home()
    store = home / ".local/share/elesim-ctl"
    links = {
        home / ".local/bin/elesim-ctl": "tools/elesim-ctl",
        Path(os.environ.get("CODEX_HOME") or home / ".codex") / "skills/elesim": "skills/elesim",
    }
    for link, relative in links.items():
        if link.is_symlink():
            target = link.readlink()
            if not (target.is_relative_to(store) and re.fullmatch(
                    r"[a-f0-9]{40}/workbench/" + re.escape(relative), str(target.relative_to(store)))):
                raise SystemExit(f"Refusing to replace existing link: {link}")
        elif link.exists():
            raise SystemExit(f"Refusing to replace existing path: {link}")
    sha = os.environ.get("ELESIM_CTL_REV")
    if not sha:
        sha = subprocess.check_output(["git", "ls-remote", "--exit-code",
            f"https://github.com/{REPO}.git", "refs/heads/main"], text=True).split()[0]
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise SystemExit("ELESIM_CTL_REV must be a full commit ID")
    store.mkdir(parents=True, exist_ok=True)
    release = store / sha
    if release.is_symlink():
        raise SystemExit("Unexpected symlink at release path")
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        stage = Path(tmp) / "release"
        for relative in FILES:
            output = stage / "workbench" / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "--proto", "=https", "-fsS", "--retry", "2",
                            "--max-time", "45", "-o", str(output),
                            f"https://raw.githubusercontent.com/{REPO}/{sha}/workbench/{relative}"],
                           check=True)
            if not output.stat().st_size:
                raise SystemExit(f"Empty download: {relative}")
            if release.exists() and (release / "workbench" / relative).read_bytes() != output.read_bytes():
                raise SystemExit(f"Local copy changed: {relative}")
        (stage / "workbench/tools/elesim-ctl").chmod(0o755)
        if not release.exists():
            stage.rename(release)
    for link, relative in links.items():
        link.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=link.parent) as tmp:
            staged = Path(tmp) / "link"
            staged.symlink_to(release / "workbench" / relative)
            staged.replace(link)
    print(f"Installed elesim-ctl and $elesim at {sha}. Run from a matching EleSim development checkout.")


if __name__ == "__main__":
    main()
