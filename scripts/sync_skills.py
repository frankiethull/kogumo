# SPDX-License-Identifier: Apache-2.0
"""Sync the canonical agent skill into both installed packages.

Canonical source: .agents/skills/<skill>/
Generated copies: python/kogumo/skills/<skill>/
                  r/inst/skills/<skill>/

Copies are committed because subdirectory installs build from
python/ or r/ alone and cannot reach the repo root. Edit only the
canonical source, then run this script and commit the refreshed
copies. With --check, exit nonzero if any copy drifts.
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANONICAL = ROOT / ".agents" / "skills"
DESTINATIONS = [
    ROOT / "python" / "kogumo" / "skills",
    ROOT / "r" / "inst" / "skills",
]


def skill_names() -> list[str]:
    if not CANONICAL.is_dir():
        return []
    return sorted(
        p.name for p in CANONICAL.iterdir()
        if p.is_dir() and (p / "SKILL.md").is_file()
    )


def relative_files(base: Path) -> set[Path]:
    return {
        p.relative_to(base) for p in base.rglob("*") if p.is_file()
    }


def drift() -> list[str]:
    problems: list[str] = []
    names = skill_names()
    for dest_root in DESTINATIONS:
        for name in names:
            src = CANONICAL / name
            dst = dest_root / name
            if not dst.is_dir():
                problems.append(f"missing copy: {dst.relative_to(ROOT)}")
                continue
            src_files = relative_files(src)
            dst_files = relative_files(dst)
            for rel in sorted(src_files - dst_files):
                problems.append(
                    f"missing file: {(dst / rel).relative_to(ROOT)}")
            for rel in sorted(dst_files - src_files):
                problems.append(
                    f"stale file: {(dst / rel).relative_to(ROOT)}")
            for rel in sorted(src_files & dst_files):
                if not filecmp.cmp(src / rel, dst / rel, shallow=False):
                    problems.append(
                        f"differs: {(dst / rel).relative_to(ROOT)}")
        if dest_root.is_dir():
            for extra in sorted(dest_root.iterdir()):
                if extra.is_dir() and extra.name not in names:
                    problems.append(
                        f"unmanaged copy: {extra.relative_to(ROOT)}")
    return problems


def sync() -> None:
    names = skill_names()
    if not names:
        raise SystemExit(f"no skills found under {CANONICAL}")
    for dest_root in DESTINATIONS:
        dest_root.mkdir(parents=True, exist_ok=True)
        for extra in dest_root.iterdir():
            if extra.is_dir() and extra.name not in names:
                shutil.rmtree(extra)
        for name in names:
            dst = dest_root / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(CANONICAL / name, dst)
            print(f"synced {name} -> {dst.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true",
        help="exit nonzero if a shipped copy drifts from canonical")
    args = parser.parse_args()
    if args.check:
        problems = drift()
        if problems:
            print("skill copies drift from .agents/skills/:",
                  file=sys.stderr)
            for problem in problems:
                print(f"  {problem}", file=sys.stderr)
            print("run: python3 scripts/sync_skills.py", file=sys.stderr)
            return 1
        print("skill copies in sync")
        return 0
    sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
