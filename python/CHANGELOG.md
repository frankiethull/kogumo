# Changelog

Python package changes, newest first. The R package records the
same releases in `r/NEWS.md`; both packages version together in
lockstep features, with independent version numbers. Each release
header below names the paired version in the other language.

## 1.11.0 (pairs with R 0.12.0)

* New `nano-v1.5` regression tier, both languages: a nano-backbone
  retrain (stage-1 lr 1e-3; stage-2 rows to 16384, heavy-tailed
  targets restored, more missingness variability), registered
  alongside `nano`, which is unchanged. Geo-mean RMSE vs
  RandomForest-default on the TabArena regression subset (13
  datasets, 222 splits, card-reported): 0.935 at the comparable
  e4/ctx4096 protocol, 0.929 at e8/ctx4096 (the shipped-default
  profile; nano v1 scores 0.938 there), 0.907 at 8 estimators
  with context 16384, which is
  also its per-tier context cap in both languages. Repo
  `Nanite-Labs/nanites-kogumo-nano-v1.5-tabular` downloads at the
  pinned revision like every other tier. Regression only;
  classification tiers remain nano and atto.

## 1.10.0 (pairs with R 0.11.0)

* Audit fixes, both languages. Experiment harness: a successful
  record must now carry the split fingerprint it was scored on
  (`fingerprint=split_fingerprint(validation_ids)` in Python,
  `fingerprint = kogumo_split_fingerprint(val_ids)` in R); missing
  or mismatched fingerprints are refused instead of the record
  being stamped with the locked fingerprint. Failed records may
  omit it and are written unverified
  (`fingerprint_verified = false`); report facts expose
  `n_unverified_fingerprint`, and pre-change logs count as
  unverified. Leaderboard ties flag only rank 1 as best, later
  equal scores as tied. Skill recipes pass the fingerprint on
  every successful record.
* Regression checkpoints download at pinned Hugging Face revisions
  for all six tiers (`HF_REVISIONS` in Python, `hf_revision` in R
  config), matching the classification discipline; a re-pushed
  repo cannot silently swap weights.
* Python: the compiled hgb extension is optional at import time,
  so a source install without a C++17 toolchain still imports the
  package; HGB estimators and hgb residual boosting raise a clear
  error only when used. HGB predict reuses serialized state cached
  at fit instead of re-serializing the forest per call.
* R: cell-embedding mask tensors are built on the input device,
  so the backbone no longer assumes CPU in `torch_where`.
* Repository: `SECURITY.md` added; push/PR CI for both languages
  (Python tests, R tests plus R CMD check, dependency license
  report and advisory vulnerability scan) parked at
  `.github/ci.yml` pending adoption into `.github/workflows/`,
  alongside a header-cleaned parked publish workflow. Backbone
  parity remains gated on local weights and is not proven by CI.

## 1.9.0 (pairs with R 0.10.0)

* Estimator-count parity cleanup, both languages. R `kogumo_oof()`
  now defaults to 8 estimators, matching `kogumo_use()` and the
  Python wrappers, instead of a silent 4. R regression gains the
  per-tier context cap and `context_size` argument Python already
  had (zepto 8192, atto 16384, others 4096, most recent rows
  kept), stores `seed` and `context_size` on the fit, and OOF,
  ensemble, conformal, boost, and explain refits preserve the
  fit's current weights, so fine-tuned or diet-trained candidates
  no longer revert to the published checkpoint during refits.
  Python examples and README snippets now run the recommended 8
  estimators, matching the R vignettes.
* Secondary opt-in speed trick, both languages:
  `oof_num_estimators` on `ResidualBoostingRegressor` and
  `kogumo_boost()`, default `None`/`NULL` inheriting the fit
  count so default behavior is unchanged. A smaller value reduces
  only the base OOF pass; residuals, gate, and shrinkage are then
  estimated on the reduced predictor while prediction keeps the
  full count, and the chosen counts are recorded on the fit.
  Evidence covers the hgb corrector only (2-estimator OOF delta
  transferred to an 8-estimator ensemble, 28 atto splits, geo
  RMSE ratio 0.9794, 15/0/13); no evidence for self-boost
  residual passes, Caruana, conformal, calibration, or
  classification. Experiment reporting checklist now records
  `oof_num_estimators`.

## 1.8.2

* Wire published atto classification weights as the default
  download in both languages, mirroring nano: separate repo
  `Nanite-Labs/nanites-kogumo-atto-tabular-classification`, pinned
  revision fad75b1, `model.safetensors`, 10-class head, distilled
  from the nano classification teacher on synthetic data only.
  `KogumoClassifier(tier="atto")` and
  `kogumo_classifier_fit(tier = "atto")` now download and cache
  atto weights (R caches classification separately from
  regression); local checkpoints and explicit backends still
  override. No API change, so this is a patch bump. Atto benchmark
  evidence is pilot only: 3 TabArena classification datasets, 30
  splits each, context 4096, 4 estimators (anneal log loss 0.0283,
  MIC 0.4543, blood-transfusion AUC about 0.746, 89/90 paired
  splits vs RF defaults, model card); the full 38-dataset TabArena
  classification run is pending for both tiers. Real-checkpoint
  tests for atto run only when `KOGUMO_CLS_ATTO_WEIGHTS` points at
  a cached local file, so CI never downloads.

## 1.8.1

* Experiment loop gains a fair external lane, both languages:
  ridge/logistic move out of the dumb baseline (median/mean or
  prior, now purely the reference) into kind `external`, alongside
  a named challenger menu with per-model licenses (tree ensembles,
  Cubist, RealMLP, EBM, AutoGluon, TabPFN, TabICLv2, Kumo Tabular
  Small) and fairness rules (same locked split, same or declared
  feature budget, tuning counted and labeled, skips recorded, no
  heavy install or weight download without user approval). The
  harness reports `best_internal`, `best_external`, and
  `improvement_external_vs_internal` in `report_facts.json`.
  No external package becomes a dependency.
* Cleanup after the classification and experiment-loop merges, both
  languages: regenerate the R man pages and NAMESPACE with
  roxygen2 8.1.2 (the package config version; the 0.9.0 pages were
  hand-edited) and add the missing `@useDynLib` tag so regeneration
  keeps native routine registration.
* Fix stale classification-weights claims in the R README (nano is
  published and downloads by default; only atto is in training),
  an invented `ProbabilityCalibrator.predict_proba()` name in the
  classification skill (the method is `transform()`), energy-framed
  examples in the R extensions vignette, and the femto parameter
  count comment (0.395M, published as 0.40M).
* R classification entry points now reject non-classification tiers
  with the same plain message as Python instead of the atto-pending
  message. The experiments skill states the classification
  recipe's 0-based label assumption, drops NaN metrics before
  recording, and explains gate-passed-with-shrinkage-0 as a
  base-only verdict. Docs-facts tests guard the stale claims and
  invented method names.
* Classification boosting gate reason now agrees with the verdict:
  shrinkage 0 is reported as a refusal, not "OOF log loss
  improves" from floating-point softmax round-trip. The
  experiments skill warns that a boosted ensemble member
  multiplies loop cost by the ensemble fold count, measured at
  recommended settings.
* Tests that instantiate torch modules now skip when the torch
  backend (libtorch) is not installed, not only when the torch
  package is missing. R-universe check environments install the
  package without the backend; the classification finetune/diet
  test errored there ("Lantern is not loaded") on 13 of 15
  configs at 0.9.0.

## 1.8.0

* Add the experiment loop for agent harnesses, in both languages: a
  bundled `kogumo-experiments` skill (frame, lock the validation
  split, dumb baseline, tier sweep, feature-engineering ideas one at
  a time, self vs hgb gated boosting, tier and boosted ensembles,
  calibration and conformal intervals or sets, leaderboard,
  best-experiment report) beside the regression and classification
  skills, synced into both packages.
* Add the experiment harness behind it: Python
  `start_experiment_session()`, `record_experiment()`,
  `best_experiment()`, `experiment_leaderboard()`,
  `write_experiment_report()`, `split_fingerprint()`; R
  `kogumo_experiment_session()` and mirrors. Sessions lock the split
  by fingerprint in `session.json`, records scored on other rows are
  refused, an optional experiment budget is enforced, failures stay
  on the leaderboard, and `leaderboard.md` plus `report_facts.json`
  are generated from `experiments.jsonl`. One on-disk schema both
  languages, proven by a shared fixture with byte-identical
  leaderboard text.
* Add docs-facts tests keeping skill and README claims (tiers,
  quantiles, label cap, checkpoint repos, API names in both
  languages, README install prompt) matched to shipped code, and a
  repeatable QA scenario for the loop under `qa/`.
* README agent sections now name the harnesses (Hermes, Codex,
  Claude, Muse, OpenCode), give a one-line install prompt, and state
  the trust facts plainly: weights download once and cache locally,
  the table never leaves the machine. No vendor adapter files; root
  `AGENTS.md` plus `.agents/skills/` remains the one standard.

## 1.7.0

* Add classification helpers for 2 to 10 labels in both languages,
  with published nano classification weights downloading by default
  and atto still in training. Python gains `KogumoClassifier` with `use()` / `fit()`,
  `predict_proba()` returning `[n, K]`, binary threshold and multiclass
  cost-matrix decisions, and `predict_topk()`; R gains
  `kogumo_classifier_use()` / `kogumo_classifier_fit()`,
  `predict(..., type = "prob")`, and `kogumo_predict_topk()`. Local
  checkpoints (`checkpoint=` / `weights_path=`) and explicit probability
  backends plug into the same surface. The stub backend is wiring only,
  never performance evidence, and fitting without a checkpoint or
  backend stops plainly.
* Add OOF probability calibration (temperature, vector, Dirichlet,
  binary Platt and isotonic one-vs-rest, auto selection by cross-fitted
  log loss), reliability tables, ECE, Brier score, log loss, OvR AUC,
  threshold tuning, decision curves, expected-cost decisions, class
  weights, prior correction, and balanced context in both languages.
* Add gated log-odds boosting, Caruana ensemble selection by log loss
  or OvR AUC, and APS/RAPS conformal prediction sets. The vendored
  hgb.cpp core gains logistic loss, sample weights, and init offsets;
  binary boosting uses one logistic booster on base log-odds, while
  multiclass boosting is one-vs-rest logistic boosters renormalized by
  softmax, not a joint softmax booster. Cross-fitted OOF log loss gates
  shrinkage in both languages, with a self-boost option. A shared
  logistic parity fixture proves Python and R scores agree to <1e-9.
* Add cross-entropy fine-tuning with optional teacher-probability
  distillation, stage-3 diet training with mixed donor context and
  held-table log-loss selection, permutation importance by log-loss
  increase, class-probability PDP, and reliability plots.
* Ship a bundled `kogumo-classification` agent skill beside
  `kogumo-regression`, synced into both packages, plus a Python wiring
  example and an R classification vignette. Nano benchmark evidence
  is pilot only (3 TabArena classification datasets, 30 splits each,
  model card); full TabArena classification is pending.
* Wire published nano classification weights as the default download
  in both languages: separate repo
  `Nanite-Labs/nanites-kogumo-nano-tabular-classification`, pinned
  revision f1d69d8, `model.safetensors`, 10-class head. Atto repo
  name stays placeholder config until its checkpoint publishes.
  Python output columns are reordered from sdm recipe labels into
  class-code order; real-checkpoint tests are gated on a cached
  local file so CI never downloads.

## 1.6.0

* Add vendored hgb.cpp histogram gradient boosting as an opt-in
  tree residual corrector: `ResidualBoostingRegressor(
  residual_estimator="hgb")` in Python, `kogumo_boost(
  residual = "hgb")` in R, behind the existing out-of-fold gate.
  Default stays self-boosting. One clean-room C++17 header
  (`cpp/hgb.hpp`, synced copies in both packages) is the whole
  implementation: 255 value bins plus a missing bin, leaf-wise
  growth, L2 regularization, shrinkage. No XGBoost, LightGBM, or
  CatBoost dependency. `HGBRegressor` (Python) and `kogumo_hgb()`
  (R) expose it directly with identical defaults (max_iter 200,
  learning_rate 0.06, max_leaf_nodes 31); a shared fixture proves
  cross-language predictions agree to <1e-9. On the census income
  many-table testbed the gated tree corrector captured about six
  times the pinball gain of self-boosting (held-state pinball
  0.17350 to 0.1707 vs 0.17306); one gated round is the whole
  effect, second-round residual predictions anti-correlate.
  Squared loss only, numeric features only. The Python package now
  ships a compiled extension: wheels are platform-specific and
  source builds need a C++17 compiler. R gains `src/` with
  portable Makevars (OpenMP where the toolchain ships it, serial
  fallback on macOS) and a C++17 SystemRequirements.

## 1.5.1

* Prepare the Python package for PyPI: `pip install kogumo`. The
  structured-data-models dependency now comes from PyPI
  (`>=0.4,<0.5`, tested against 0.4.0) instead of a pinned git
  commit, which PyPI rejects in uploaded metadata. Releases go out
  through GitHub Actions trusted publishing on a `v*` tag, no API
  token. Package metadata gains readme, authors, project urls, and
  classifiers. R is unchanged apart from the version bump and the
  bundled skill now leading with `pip install kogumo`.

## 1.5.0

* Add stage-3 diet training for a family of related tables that
  share a schema: `diet_train(model, tables, target=...,
  validation_tables=..., static_cols=...)` on the low-level model
  and `KogumoRegressor.diet(tables, ...)` on the estimator, with
  `diet_history_` stored on the estimator. Recommended defaults are
  full fine-tuning at `lr=1e-4` for `steps=450`, `context_size=1024`,
  `query_size=256`, and mixed donor context (`donor_frac=0.5`), so
  static per-table spec columns vary inside the context and can be
  learned. Whole tables are held out for validation
  (`validation_tables`, else `val_table_frac=0.2` split by table)
  and checkpoint selection uses normalized pinball on those tables.
  `n_seeds > 1` trains several seeds and weight-averages them
  (model soup); `temporal=True` samples contiguous context blocks
  followed by the query block for time-ordered tables. R gains the
  matching `kogumo_diet()` with identical defaults.
* Change single-table fine-tuning defaults in both languages:
  `lr` 1e-6 to 1e-5 (1e-6 was far too gentle to move the
  checkpoint), and checkpoint selection now defaults to
  `val_metric="pinball"`, with `"rmse"` still available. Both
  validation metrics are recorded in the history either way.
* Fix LoRA wrappers in both languages so code that reads a wrapped
  layer's weight or bias directly sees the merged weight (base plus
  LoRA delta) and the base bias, instead of the frozen base weight.
* Document the diet recipe, evidence, and limits in the READMEs and
  the bundled `kogumo-regression` skill, with a runnable synthetic
  smoke example at `examples/diet.py` and a matching R vignette,
  `vignette("diet", package = "kogumo")`.

## 1.4.0

* Ship a usage-facing agent skill inside the installed package:
  `kogumo-regression` teaches an agent harness how to solve
  regression problems with kogumo (tier choice, context semantics,
  honest evaluation, conformal intervals, ensembling, gated
  boosting, fine-tuning limits, explainability). Canonical source
  is `.agents/skills/kogumo-regression/` in the repository; the
  bundled copy under `kogumo/skills/` is generated by
  `scripts/sync_skills.py` and checked for drift.
* Add `install_skills()` and `skills_path()`: copy the bundled
  skill into a project's `.agents/skills/` on explicit call, or
  locate the bundled copy. No post-install hooks; a differing
  existing copy is refused unless `overwrite=True`.
* R gains the matching `kogumo_install_skills()` and
  `kogumo_skills_path()`, with the skill under `inst/skills/`.
* Add root `AGENTS.md`: maintainer rules for the metarepo,
  including the Python/R parity rule and the skill sync rule. One
  general standard only, no vendor adapter files.

