# SPDX-License-Identifier: Apache-2.0
"""Bundled agent skill tests (offline, no checkpoints)."""
import pytest

from kogumo import install_skills, skills_path


def _frontmatter(text):
    assert text.startswith("---\n")
    end = text.index("\n---\n", 4)
    fields = {}
    for line in text[4:end].splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


def test_bundled_skill_exists_with_frontmatter():
    skill = skills_path() / "kogumo-regression" / "SKILL.md"
    assert skill.is_file()
    fields = _frontmatter(skill.read_text(encoding="utf-8"))
    assert fields["name"] == "kogumo-regression"
    assert "regression" in fields["description"]
    for ref in ("tiers.md", "api.md", "pitfalls.md"):
        assert (skill.parent / "references" / ref).is_file()


def test_install_skills_copies_and_is_idempotent(tmp_path):
    dest = install_skills(tmp_path / ".agents" / "skills")
    installed = dest / "kogumo-regression" / "SKILL.md"
    assert installed.is_file()
    assert installed.read_bytes() == (
        skills_path() / "kogumo-regression" / "SKILL.md"
    ).read_bytes()
    # Second call with identical contents is a no-op, not an error.
    assert install_skills(dest) == dest


def test_install_skills_refuses_differing_copy(tmp_path):
    dest = install_skills(tmp_path / "skills")
    target = dest / "kogumo-regression" / "SKILL.md"
    target.write_text("locally edited\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        install_skills(dest)
    assert target.read_text(encoding="utf-8") == "locally edited\n"
    install_skills(dest, overwrite=True)
    assert target.read_bytes() == (
        skills_path() / "kogumo-regression" / "SKILL.md"
    ).read_bytes()
