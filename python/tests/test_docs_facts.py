# SPDX-License-Identifier: Apache-2.0
"""Docs-facts tests: skill and README claims match shipped code.

The markdown stays prose, not a template; these checks catch a fact
left behind when the model, the tiers, or the API change. They run
against the repository checkout and skip in an installed-package
layout where the canonical skills are not present.
"""
import re
from pathlib import Path

import pytest

import kogumo
from kogumo.config import (CLS_TIERS, HF_CLASSIFICATION_REPOS,
                           HF_REPOS, MAX_CLASSES, NUM_QUANTILES,
                           PUBLISHED_CLS_TIERS, TIERS)

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / ".agents" / "skills"

pytestmark = pytest.mark.skipif(
    not SKILLS.is_dir(),
    reason="canonical skills not present in this install layout")


def skill_dirs():
    return sorted(p for p in SKILLS.iterdir()
                  if (p / "SKILL.md").is_file())


def skill_text():
    return "\n".join(
        p.read_text(encoding="utf-8")
        for skill in skill_dirs()
        for p in sorted(skill.rglob("*.md")))


def test_skill_frontmatter():
    for skill in skill_dirs():
        text = (skill / "SKILL.md").read_text(encoding="utf-8")
        assert text.startswith("---\n"), skill
        head = text.split("\n---\n", 1)[0]
        assert re.search(rf"^name: {skill.name}$", head, re.M), skill
        description = re.search(r"^description: (.+)$", head, re.M)
        assert description and len(description.group(1)) >= 80, skill


def test_tier_facts_match_config():
    assert TIERS == ("micro", "nano", "nano-v1.5", "pico", "femto",
                     "atto", "zepto")
    tiers_md = (SKILLS / "kogumo-regression" / "references" /
                "tiers.md").read_text(encoding="utf-8")
    for tier in TIERS:
        assert re.search(rf"^\| {tier} \|", tiers_md, re.M), tier
    experiments = (SKILLS / "kogumo-experiments" /
                   "SKILL.md").read_text(encoding="utf-8")
    for tier in TIERS:
        assert tier in experiments, tier
    assert NUM_QUANTILES == 99
    assert "99 quantiles" in experiments
    assert "0.01 to 0.99" in experiments


def test_classification_facts_match_config():
    assert MAX_CLASSES == 10
    assert CLS_TIERS == ("nano", "atto")
    assert PUBLISHED_CLS_TIERS == ("nano", "atto")
    text = skill_text()
    assert "2 to 10 labels" in text
    for repo in HF_CLASSIFICATION_REPOS.values():
        assert repo in text, repo
    for repo in HF_REPOS.values():
        # Regression repos are named by template or explicitly.
        assert repo in text or \
            "Nanite-Labs/nanites-kogumo-<tier>-tabular" in text


def test_r_api_names_in_skills_are_exported():
    namespace = (ROOT / "r" / "NAMESPACE").read_text(encoding="utf-8")
    exported = set(re.findall(r"^export\((kogumo_[a-z_]+)\)",
                              namespace, re.M))
    named = set(re.findall(r"`(kogumo_[a-z_]+)\(\)`", skill_text()))
    assert named, "skills should name R functions"
    assert named <= exported, named - exported


def test_python_api_names_in_skills_exist():
    text = skill_text()
    imported = set()
    for block in re.findall(r"from kogumo import \(([^)]*)\)", text):
        imported.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", block))
    for block in re.findall(r"from kogumo import ([A-Za-z_, ]+)",
                            text):
        imported.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", block))
    assert imported, "skills should import from kogumo"
    missing = {name for name in imported
               if name not in kogumo.__all__}
    assert not missing, missing
    # Backticked CamelCase estimator names must be real exports,
    # except named external-lane challengers, which are other
    # packages' estimators by design.
    external_names = {
        "HistGradientBoostingRegressor",
        "HistGradientBoostingClassifier",
        "RealMLP_TD_Regressor", "RealMLP_TD_Classifier",
        "ExplainableBoostingRegressor",
        "ExplainableBoostingClassifier",
        "TabPFNRegressor", "TabPFNClassifier",
        "TabICLRegressor", "TabICLClassifier",
        "TabM_D_Regressor", "TabM_D_Classifier",
        "KNeighborsRegressor", "KNeighborsClassifier",
        "GaussianProcessRegressor",
    }
    named = set(re.findall(r"`([A-Z][A-Za-z]+(?:Regressor|Classifier|"
                           r"Ensemble|Session|Backend))`", text))
    assert named - external_names <= set(kogumo.__all__), \
        named - external_names - set(kogumo.__all__)


def test_experiment_harness_names_exist_both_languages():
    text = (SKILLS / "kogumo-experiments" / "SKILL.md").read_text(
        encoding="utf-8") + (SKILLS / "kogumo-experiments" /
                             "references" / "recipes.md").read_text(
                                 encoding="utf-8")
    for name in ("start_experiment_session", "record_experiment",
                 "split_fingerprint", "write_experiment_report",
                 "experiment_leaderboard", "best_experiment"):
        assert name in text, name
        assert name in kogumo.__all__, name
    namespace = (ROOT / "r" / "NAMESPACE").read_text(encoding="utf-8")
    for name in ("kogumo_experiment_session",
                 "kogumo_record_experiment",
                 "kogumo_split_fingerprint",
                 "kogumo_experiment_report",
                 "kogumo_experiment_leaderboard",
                 "kogumo_best_experiment"):
        assert name in text, name
        assert f"export({name})" in namespace, name


def test_readme_agent_prompt_commands_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install kogumo" in readme
    assert "install_skills()" in readme
    assert "kogumo_install_skills()" in readme
    assert "kogumo-experiments" in readme
    for harness in ("Hermes", "Codex", "Claude", "Muse",
                    "OpenCode"):
        assert harness in readme, harness
    assert "install_skills" in kogumo.__all__
    namespace = (ROOT / "r" / "NAMESPACE").read_text(encoding="utf-8")
    assert "export(kogumo_install_skills)" in namespace


def test_no_vendor_adapter_files():
    for name in (".claude", ".codex", ".cursor", ".gemini",
                 ".opencode", "CLAUDE.md", "GEMINI.md"):
        assert not (ROOT / name).exists(), name


def test_no_stale_classification_weights_claims():
    # Nano and atto classification weights are both published.
    # Any pending/placeholder claim in shipped docs is stale.
    stale = ("atto is in training", "atto classification is still",
             "atto pending", "atto weights are unpublished",
             "placeholder name", "Classification weights are not "
             "published", "Checkpoints pending")
    docs = ["README.md", "python/README.md", "r/README.md",
            "AGENTS.md"]
    docs += [str(p.relative_to(ROOT))
             for p in SKILLS.rglob("*.md")]
    for rel in docs:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for phrase in stale:
            assert phrase not in text, (rel, phrase)
    # Regression revisions are pinned for every tier.
    from kogumo.config import HF_REVISIONS, TIERS as _TIERS
    assert set(HF_REVISIONS) == set(_TIERS)
    assert HF_REVISIONS == {
        "micro": "19595291f1c447f54a47909b4115b6d1f111b110",
        "nano": "89b3e69390dc0ab2a56d6f3000cd6a50ce9933b3",
        "nano-v1.5": "64a6116546f515d3ed640e0423e3687e993b0d56",
        "pico": "d66351fba8f9294ffc7533be38a245f021bb0193",
        "femto": "3052052eea41102e09d11cce074c1bc2485a4806",
        "atto": "43725c69beb4fdc325d7ddd0a6eaa498865cfc1c",
        "zepto": "25b2114fcfa333e30c80b9aa09bc0ed00ce04702",
    }
    # Both pinned classification revisions are the shipped facts.
    from kogumo.config import HF_CLASSIFICATION_REVISIONS
    assert HF_CLASSIFICATION_REVISIONS == {
        "nano": "f1d69d8a2162b9ded55a21c81706a005ace433a4",
        "atto": "fad75b175cde7a69b2775533055605abf9f3d50d",
    }


def test_skill_method_names_exist():
    # Class.method() names in skill tables must be real methods.
    text = skill_text()
    for cls_name, method in re.findall(
            r"`([A-Z][A-Za-z]+)\.([a-z_]+)\(\)`", text):
        cls = getattr(kogumo, cls_name, None)
        if cls is not None:
            assert hasattr(cls, method), f"{cls_name}.{method}"


def test_external_lane_structure():
    # Ridge/logistic are external challengers, never baseline rows,
    # and the challenger menu names every lane entry with licenses.
    recipes = (SKILLS / "kogumo-experiments" / "references" /
               "recipes.md").read_text(encoding="utf-8")
    assert '"ridge-external", "external"' in recipes
    assert '"logistic-external", kind="external"' in recipes
    assert "ridge-baseline" not in skill_text()
    external = (SKILLS / "kogumo-experiments" / "references" /
                "external.md").read_text(encoding="utf-8")
    for name in ("ridge", "HistGradientBoosting", "RandomForest",
                 "ExtraTrees", "ranger", "XGBoost", "LightGBM",
                 "CatBoost", "Cubist", "RealMLP", "EBM",
                 "ElasticNet", "SVM", "KNN", "TabM", "ModernNCA",
                 "AutoGluon", "TabPFN", "TabICLv2",
                 "Kumo Tabular Small"):
        assert name in external, name
    for license_name in ("BSD-3-Clause", "Apache-2.0", "MIT",
                         "GPL-3", "GPL-2", "OpenMDW-1.1",
                         "non-commercial"):
        assert license_name in external, license_name
    skill = (SKILLS / "kogumo-experiments" /
             "SKILL.md").read_text(encoding="utf-8")
    assert "best_external" in skill
    assert "kind `external`" in skill


def test_external_packages_not_dependencies():
    # The challenger menu is knowledge, not a dependency list.
    pyproject = (ROOT / "python" / "pyproject.toml").read_text(
        encoding="utf-8").lower()
    description = (ROOT / "r" / "DESCRIPTION").read_text(
        encoding="utf-8").lower()
    for pkg in ("xgboost", "lightgbm", "catboost", "tabpfn",
                "tabicl", "pytabkit", "autogluon", "interpret"):
        assert pkg not in pyproject, pkg
    for pkg in ("xgboost", "lightgbm", "catboost", "cubist",
                "ranger", "glmnet"):
        assert pkg not in description, pkg
