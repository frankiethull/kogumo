# SPDX-License-Identifier: Apache-2.0
"""Bundled agent skill: usage instructions that ship with the package.

The canonical skill lives in the repository at
``.agents/skills/kogumo-regression/``; a generated copy ships inside
this package so an installed kogumo carries version-matched usage
instructions for agent harnesses. Nothing is written anywhere until
:func:`install_skills` is called explicitly.
"""
from __future__ import annotations

import filecmp
import shutil
from importlib import resources
from pathlib import Path


def skills_path() -> Path:
    """Return the directory holding the bundled agent skills.

    Each skill is a subdirectory containing a ``SKILL.md`` file.
    """
    path = Path(str(resources.files("kogumo") / "skills"))
    if not path.is_dir():
        raise FileNotFoundError(
            f"bundled skills not found at {path}; the installed "
            "package may be incomplete"
        )
    return path


def _bundled_skills() -> list[Path]:
    return sorted(
        p for p in skills_path().iterdir()
        if p.is_dir() and (p / "SKILL.md").is_file()
    )


def _identical(src: Path, dst: Path) -> bool:
    src_files = {p.relative_to(src) for p in src.rglob("*") if p.is_file()}
    dst_files = {p.relative_to(dst) for p in dst.rglob("*") if p.is_file()}
    if src_files != dst_files:
        return False
    return all(
        filecmp.cmp(src / rel, dst / rel, shallow=False)
        for rel in src_files
    )


def install_skills(dest: str | Path | None = None,
                   overwrite: bool = False) -> Path:
    """Copy the bundled agent skills into a project's skills directory.

    Parameters
    ----------
    dest : str, Path, or None
        Directory that will contain one subdirectory per skill.
        None means ``./.agents/skills`` under the current working
        directory, the general community-standard location agent
        harnesses read.
    overwrite : bool
        Replace an existing skill directory whose contents differ
        from the bundled copy. Identical copies are left alone
        either way. Without this, a differing existing copy raises
        ``FileExistsError`` and nothing is written.

    Returns
    -------
    Path
        The destination directory.
    """
    dest = Path(dest) if dest is not None else Path.cwd() / ".agents" / "skills"
    skills = _bundled_skills()
    if not skills:
        raise FileNotFoundError(
            f"no bundled skills found under {skills_path()}"
        )
    conflicts = [
        skill.name for skill in skills
        if (dest / skill.name).exists()
        and not _identical(skill, dest / skill.name)
    ]
    if conflicts and not overwrite:
        raise FileExistsError(
            "existing skill(s) differ from the bundled copy: "
            + ", ".join(conflicts)
            + f" under {dest}; pass overwrite=True to replace"
        )
    dest.mkdir(parents=True, exist_ok=True)
    for skill in skills:
        target = dest / skill.name
        if target.exists() and _identical(skill, target):
            continue
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(skill, target)
    return dest
