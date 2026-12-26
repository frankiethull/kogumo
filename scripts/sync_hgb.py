# SPDX-License-Identifier: Apache-2.0
"""Sync the vendored hgb.hpp copies from the canonical cpp/hgb.hpp.

Canonical source: cpp/hgb.hpp at the repo root. Committed copies ship
inside both packages (python/kogumo/hgb.hpp, r/src/hgb.hpp) because
subdirectory installs build from the subfolder alone and cannot reach
the repo root. Same mechanism as scripts/sync_skills.py.

Usage:
    python3 scripts/sync_hgb.py           # refresh copies
    python3 scripts/sync_hgb.py --check   # exit nonzero on drift
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANONICAL = ROOT / "cpp" / "hgb.hpp"
COPIES = [ROOT / "python" / "kogumo" / "hgb.hpp",
          ROOT / "r" / "src" / "hgb.hpp"]


def main():
    check = "--check" in sys.argv
    canonical = CANONICAL.read_bytes()
    drift = []
    for copy in COPIES:
        if not copy.exists() or copy.read_bytes() != canonical:
            drift.append(copy.relative_to(ROOT))
            if not check:
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(CANONICAL, copy)
    if check and drift:
        print("hgb.hpp drift:", ", ".join(str(d) for d in drift))
        print("run: python3 scripts/sync_hgb.py")
        return 1
    if drift and not check:
        print("synced:", ", ".join(str(d) for d in drift))
    else:
        print("hgb.hpp copies in sync")
    return 0


if __name__ == "__main__":
    sys.exit(main())
