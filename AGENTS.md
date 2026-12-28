# AGENTS.md

Maintainer rules for agents working in this repository. This is the
only agent instruction file in the repo, at the root, on purpose:
most changes here touch both languages, and every agent should see
both sides plus the parity rule in every session. Do not add nested
instruction files in subdirectories, and do not add vendor-specific
adapter files or directories. One general standard: this file plus
`.agents/skills/`.

## What kogumo is

A metarepo with two implementations of one package: tiny pretrained
tabular foundation models, 0.18M to 3.67M parameters. Regression tiers
predict 99 quantiles (levels 0.01 to 0.99) in a single in-context
forward pass. Classification uses the upstream 10-class head for 2 to
10 labels, binary included as K = 2.

- Nano classification weights are published and download by default;
  atto classification is in training and stays adapter-first. Local
  checkpoints and explicit probability backends plug into the same
  helpers; the stub backend is wiring only and its numbers are never
  performance evidence. Nano benchmark evidence is pilot only (3
  TabArena classification datasets, 30 splits each); do not present
  it as a full benchmark result.
- Pretrained. `use()` and `fit()` are the same operation: labeled
  rows become context for in-context learning, no parameters train.
  `use` is the honest verb and leads in docs; `fit` exists for
  scikit-learn and R convention.
- Six tiers, largest to smallest: micro (3.67M), nano (2.22M), pico
  (0.72M), femto (0.40M), atto (0.35M, distilled, sits between femto
  and zepto), zepto (0.18M, distilled). Checkpoint repos are
  `Nanite-Labs/nanites-kogumo-<tier>-tabular` on Hugging Face.
  Classification repos are separate from regression. Nano is live at
  `Nanite-Labs/nanites-kogumo-nano-tabular-classification` (pinned
  revision in config, default download wired both languages); atto,
  `Nanite-Labs/nanites-kogumo-atto-tabular-classification`, is a
  placeholder name until its checkpoint publishes.
  Verify tier names, sizes, and ids against `python/kogumo/config.py`
  and `r/R/config.R` before writing them anywhere.
- Code and weights are Apache-2.0. Weights were trained from scratch
  on synthetic data; upstream Kumo weights are not redistributed.
  Keep attribution to NVIDIA's structured-data-models in NOTICE
  accurate when adapted code changes.

## Repo map

- `python/` the Python package: `kogumo/` source, `tests/`,
  `examples/`, `pyproject.toml`, `README.md`.
- `r/` the R package: `R/` source, `man/`, `tests/testthat/`,
  `vignettes/`, `inst/`, `DESCRIPTION`, `NAMESPACE`, `NEWS.md`,
  `README.md`. Pure R torch, no Python, no reticulate.
- `README.md` at the root is the landing page: tier table, install
  and examples for both languages, parity table.
- `.agents/skills/kogumo-regression/`,
  `.agents/skills/kogumo-classification/`, and
  `.agents/skills/kogumo-experiments/` are the usage-facing skills
  that teach an agent harness how to solve regression and
  classification problems with kogumo and how to run the full
  experiment loop (locked split, baseline, tier sweep, features,
  self vs hgb gated boosting, ensembles, conformal, best-experiment
  report). They are product surfaces, not maintainer documentation.
  Maintainer procedures belong in this file, not in the skills.
- The experiment harness (`python/kogumo/experiments.py`,
  `r/R/experiments.R`) is parity surface: same on-disk schema
  (`session.json`, `experiments.jsonl`), same leaderboard text,
  proven by the shared fixture in both test trees. Docs-facts tests
  (`python/tests/test_docs_facts.py`) keep skill and README claims
  (tiers, quantiles, label cap, HF repos, API names) matched to
  code; keep them green when facts change.

## The parity rule

Python and R expose the same feature surface. This is the point of
the metarepo and the easiest thing to break.

- A change to one language mirrors in the other in the same PR, or
  the PR description states the asymmetry plainly and why.
- Mirroring covers code, exports, tests, examples or vignettes, the
  root README parity table, and both subfolder READMEs.
- Known intentional differences are documented, not hidden. Example:
  quantile column arguments are 0-based in Python and 1-based in R,
  classification class codes are 0-based in Python and 1-based in R,
  and point prediction defaults differ (Python median, R `predict`
  type `"numeric"` is the mean over quantiles, `"median"` is q050).
  Do not silently "fix" a documented difference in one language.
- Parity claims need a shared fixture or a direct numeric comparison
  with the tolerance stated. "Looks the same" is not parity.

## Release bookkeeping, every change

- Bump the version in both packages for every merged change:
  `python/pyproject.toml` and `r/DESCRIPTION`. Minor bump for new
  features or API, patch bump for fixes and docs-only changes.
- Add a NEWS entry in `r/NEWS.md` and the matching entry in
  `python/CHANGELOG.md`, newest first, describing both languages.
- Check for build artifacts before committing: no `build/`, `dist/`,
  `*.egg-info/`, `*.Rcheck/`, tarballs, or caches in the tree.
- Small commits, pushed promptly. No giant accumulated snapshots.

## Claims discipline

- Every public claim (README, skill, NEWS, PR description) must
  resolve to exported code a stranger can call. If a feature is
  experiment code in a workspace, it is unshipped; say so.
- No benchmark number without the run behind it: dataset, split,
  context size, estimators, seed spread where it matters. Report
  absolute deltas on small-base metrics; percentages there are noise
  dressed as signal.
- Temporal or grouped data needs blocked or grouped splits in
  examples and diagnostics. Shuffled folds leak regime neighbors and
  every downstream number chases the leak.
- State limitations in the same breath as the feature: coverage is
  measured on held-out data, not nominal; single-dataset fine-tuning
  gains are small and seed-noisy; local explanations are occlusion,
  not Shapley values, and importance is not causal.

## The skill and its copies

- Canonical skill sources: `.agents/skills/kogumo-regression/`,
  `.agents/skills/kogumo-classification/`, and
  `.agents/skills/kogumo-experiments/`. Edit only there.
- Committed generated copies ship inside both installed packages under
  `python/kogumo/skills/` and `r/inst/skills/`. Copies are committed because
  subdirectory installs (`pip install` with `subdirectory=python`,
  `remotes::install_github(subdir = "r")`) build from the subfolder
  alone and cannot reach the repo root.
- After editing the canonical skill, run `python3 scripts/sync_skills.py`
  and commit the refreshed copies in the same PR.
  `python3 scripts/sync_skills.py --check` must pass; it exits
  nonzero on drift.
- Skill recipes must use the real current API. Read the exports and
  examples before editing a recipe, and run the recipe end to end
  on small data before shipping it. An agent will copy it verbatim.
- No post-install hooks. The install helpers
  (`kogumo.install_skills()` in Python, `kogumo_install_skills()` in
  R) copy the bundled skill into a project's `.agents/skills/` only
  when a user or agent explicitly calls them.

## Vendored C++ core

- Canonical source: `cpp/hgb.hpp` (histogram gradient boosting for
  squared-loss regression correction and logistic classification
  correction). Committed copies ship inside both packages
  (`python/kogumo/hgb.hpp`, `r/src/hgb.h`) for subdirectory
  installs, same mechanism as the skill copies. Edit only the
  canonical file, run `python3 scripts/sync_hgb.py`, commit the
  refreshed copies; `--check` must pass. Cross-language parity is
  proven by the shared fixture in `python/tests/fixtures/` and
  `r/tests/testthat/fixtures/` (tolerance <1e-9), not assumed.
- No heavy boosting dependency (XGBoost, LightGBM, CatBoost) and
  no pybind11/Rcpp: Python binds via the C API, R via `.Call`.
  Portable flags only, never `-march=native` in packaged builds.

## Python

- scikit-learn estimators stay clone and cross-validation safe:
  constructor parameters stored verbatim, no logic in `__init__`,
  fitted state in trailing-underscore attributes, `use()` alias kept
  on every wrapper.
- Every import in shipped code is a declared dependency in
  `pyproject.toml`, not an examples extra or a transitive accident.
  Optional features (plots) go in extras with informative errors.
- Numerical columns only in the sklearn interface; NaN in X is
  allowed. Keep that contract or change it in both languages.
- Examples in `python/examples/` must execute. If you change an API,
  run the affected example.
- Tests: `cd python && python -m pytest tests/ -q`. Keep tests
  offline where possible; mock downloads, use local checkpoints.
- Packaging: skill markdown ships via setuptools package-data and
  `MANIFEST.in`. After packaging changes, build wheel and sdist and
  inspect contents; do not assume data files rode along.

## R

- S3 first. No R6, no S4. Pipe-friendly wrappers over the functional
  cores, tidy frames out, plain-sentence print methods.
- Pure R torch. No reticulate, no Python at runtime or otherwise.
- No hard tidymodels or tibble dependency. tibble output when tibble
  is installed, data frame otherwise. Optional adapters (DALEX, iml,
  ggplot2) stay in Suggests with informative errors.
- NAMESPACE and man pages are roxygen2 output. Edit roxygen comments
  and regenerate when roxygen2 is available; if you hand-edit Rd or
  NAMESPACE, match the generated style exactly and say so in the PR.
- Tests: `cd r && Rscript -e 'testthat::test_local()'`. Weight-backed
  tests skip cleanly when weights are unavailable; keep it that way.
- `R CMD check --no-manual` before a release-shaped PR. Report the
  exact scope you ran and every note or warning, including
  pre-existing ones, labeled as such.

## Stranger install check

Before calling a change merge-ready, install each package the way
the README tells a stranger to, from a neutral directory, import or
load it, and run one end-to-end prediction. Note heavy downloads a
CPU-only user would pay for (CUDA torch stack, libtorch). A static
consistency check is not an install test.

## Licensing

- Apache-2.0 for code and weights. New dependencies and copied code
  must be commercial-friendly; surface the license terms in the PR
  before pulling anything in. Unclear license means stop and ask.
- Keep SPDX headers on source files, matching the existing style.

## Working style

- Read the actual file, PR, or issue in front of you before building
  on it. Do not reconstruct work from memory or stale local clones.
- Fix, do not stall: when a doc and the code disagree, follow the
  code, fix the doc, and note it in the PR.
- Plain reporting: what changed, what was verified and how, what was
  not verified. No claim without an observed run behind it.
