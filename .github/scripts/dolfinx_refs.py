# Copyright (C) 2026 Jørgen S. Dokken
#
# This file is part of DOLFINX_MPC
#
# SPDX-License-Identifier:    MIT
"""Find the DOLFINx that this version of DOLFINx-MPC is for.

DOLFINx-MPC X.Y needs DOLFINx X.Y. That is the newest release of DOLFINx X.Y, or
main if there is none yet. Writes the git refs of DOLFINx, Basix, UFL and FFCx to
$GITHUB_OUTPUT.
"""

import os
import re
import subprocess
import tomllib
import urllib.request
from pathlib import Path

PYPROJECT = Path(__file__).parents[2] / "python" / "pyproject.toml"
DOLFINX = "FEniCS/dolfinx"
# The refs that a DOLFINx release is built with
REFS = f"https://raw.githubusercontent.com/{DOLFINX}/{{}}/.github/workflows/fenicsx-refs.env"


def remote_tags(repository: str) -> set[str]:
    """Return the tags of a git remote."""
    refs = subprocess.run(
        ["git", "ls-remote", "--tags", "--refs", repository],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {line.split("refs/tags/")[1] for line in refs.splitlines()}


def minor_version() -> str:
    """Return the X.Y of the version in pyproject.toml."""
    version = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    return ".".join(version.split(".")[:2])


def newest_release(minor: str) -> str | None:
    """Return the newest tag of DOLFINx X.Y, if it is released."""
    tag = re.compile(rf"v{re.escape(minor)}\.(\d+)(?:\.post(\d+))?")
    found = [
        (int(m[1]), int(m[2] or -1), t)
        for t in remote_tags(f"https://github.com/{DOLFINX}")
        if (m := tag.fullmatch(t))
    ]
    return max(found)[2] if found else None


def main() -> None:
    refs = dict.fromkeys(("dolfinx", "basix", "ufl", "ffcx"), "main")
    if (release := newest_release(minor_version())) is not None:
        refs["dolfinx"] = release
        with urllib.request.urlopen(REFS.format(release), timeout=60) as f:
            env = dict(line.split("=", 1) for line in f.read().decode().split())
        refs |= {name: env[f"{name}_ref"] for name in ("basix", "ufl", "ffcx")}
    print(refs)
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as f:
            f.writelines(f"{name}={ref}\n" for name, ref in refs.items())


if __name__ == "__main__":
    main()
