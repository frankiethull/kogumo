# kogumo 0.12.0 (pairs with Python 1.11.0)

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

# kogumo 0.11.0 (pairs with Python 1.10.0)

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

# kogumo 0.10.0 (pairs with Python 1.9.0)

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

# kogumo 0.9.2

* Wire published atto classification weights as the default
  download in both languages, mirroring nano: separate repo
  `Nanite-Labs/nanites-kogumo-atto-tabular-classification`, pinned
  revision fad75b1, `model.safetensors`, 10-class head, distilled
  from the nano classification teacher on synthetic data only.
  `kogumo_classifier_fit(tier = "atto")` and Python
  `KogumoClassifier(tier="atto")` now download and cache atto
  weights (classification cached separately from regression);
  local checkpoints and explicit backends still override. No API
  change, so this is a patch bump. Atto benchmark evidence is
  pilot only: 3 TabArena classification datasets, 30 splits each,
  context 4096, 4 estimators (anneal log loss 0.0283, MIC 0.4543,
  blood-transfusion AUC about 0.746, 89/90 paired splits vs RF
  defaults, model card); the full 38-dataset TabArena
  classification run is pending for both tiers. Real-checkpoint
  tests for atto run only when `KOGUMO_CLS_ATTO_WEIGHTS` points at
  a cached local file, so CI never downloads.

# kogumo 0.9.1

* Experiment loop gains a fair external lane, both languages:
  ridge/logistic move out of the dumb baseline (median/mean or
  prior, now purely the reference) into kind `external`, alongside
  a named challenger menu with per-model licenses (tree ensembles,
  Cubist, RealMLP, EBM, AutoGluon, TabPFN, TabICLv2, Kumo Tabular
  Small) and fairness rules (same locked split, same or declared
  feature budget, tuning counted and labeled, skips recorded, no
  heavy install or weight download without user approval). The
  harness reports `best_internal`, `best_external`, and
  `improvement_external_vs_internal` in `report_facts.json`,
  mirroring Python.
  No external package becomes a dependency.
* Cleanup after the classification and experiment-loop merges, both
  languages: man pages and NAMESPACE regenerated with roxygen2
  8.1.2 (the package config version), superseding the hand-edited
  0.9.0 pages; added the missing `@useDynLib` tag so regeneration
  keeps native routine registration, and fixed shared-page
  parameter docs roxygen2 8 renders from the comments.
* Fix stale classification-weights claims in the R README (nano is
  published and downloads by default; only atto is in training),
  an invented `ProbabilityCalibrator.predict_proba()` name in the
  classification skill (the method is `transform()`), energy-framed
  examples in the extensions vignette, and the femto parameter
  count comment (0.395M, published as 0.40M).
* `kogumo_classifier_fit()` and `kogumo_download_weights()` now
  reject non-classification tiers with the same plain message as
  Python instead of the atto-pending message. The experiments
  skill states the classification recipe's 0-based label
  assumption, drops NaN metrics before recording, and explains
  gate-passed-with-shrinkage-0 as a base-only verdict. Docs-facts
  tests guard the stale claims and invented method names.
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

# kogumo 0.9.0

* Add the experiment loop for agent harnesses, in both languages: a
  bundled `kogumo-experiments` skill (frame, lock the validation
  split, dumb baseline, tier sweep, feature-engineering ideas one at
  a time, self vs hgb gated boosting, tier and boosted ensembles,
  calibration and conformal intervals or sets, leaderboard,
  best-experiment report) beside the regression and classification
  skills, synced into both packages.
* Add the experiment harness behind it: R
  `kogumo_experiment_session()`, `kogumo_record_experiment()`,
  `kogumo_best_experiment()`, `kogumo_experiment_leaderboard()`,
  `kogumo_experiment_report()`, `kogumo_split_fingerprint()`,
  `kogumo_add_steering()`; Python mirrors. Sessions lock the split
  by fingerprint in `session.json`, records scored on other rows are
  refused, an optional experiment budget is enforced, failures stay
  on the leaderboard, and `leaderboard.md` plus `report_facts.json`
  are generated from `experiments.jsonl`. One on-disk schema both
  languages, proven by a shared fixture with byte-identical
  leaderboard text. Man pages and NAMESPACE entries for the new
  functions were hand-edited in roxygen2 style (local roxygen2
  version differs from the package config).
* Add docs-facts tests keeping skill and README claims matched to
  shipped code, and a repeatable QA scenario for the loop under
  `qa/`. README agent sections name the harnesses (Hermes, Codex,
  Claude, Muse, OpenCode), give a one-line install prompt, and state
  the trust facts plainly. No vendor adapter files.

# kogumo 0.8.0

* Add classification helpers for 2 to 10 labels in both languages,
  with published nano classification weights downloading by default
  and atto still in training. R gains `kogumo_classifier_use()` /
  `kogumo_classifier_fit()`, `predict(..., type = "prob")`, binary
  threshold and multiclass cost-matrix decisions, and
  `kogumo_predict_topk()`; Python gains the matching
  `KogumoClassifier`. Local checkpoints (`weights_path=` /
  `checkpoint=`) and explicit probability backends plug into the same
  surface. The stub backend is wiring only, never performance
  evidence. Fitting atto without a checkpoint or backend stops
  plainly; nano never falls back to regression weights.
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
  logistic parity fixture proves R and Python scores agree to <1e-9.
* Add cross-entropy fine-tuning with optional teacher-probability
  distillation, stage-3 diet training with mixed donor context and
  held-table log-loss selection, permutation importance by log-loss
  increase, class-probability PDP, and reliability plots.
* Ship a bundled `kogumo-classification` agent skill beside
  `kogumo-regression`, synced into both packages, plus an R
  classification vignette and a Python wiring example. Nano
  benchmark evidence is pilot only (3 TabArena classification
  datasets, 30 splits each, model card); full TabArena
  classification is pending.
* Wire published nano classification weights as the default download
  in both languages: separate repo
  `Nanite-Labs/nanites-kogumo-nano-tabular-classification`, pinned
  revision f1d69d8, `model.safetensors`, 10-class head. Atto repo
  name stays placeholder config until its checkpoint publishes.
  Python output columns are reordered from sdm recipe labels into
  class-code order; real-checkpoint tests are gated on a cached
  local file so CI never downloads.

# kogumo 0.7.2

* Fix grossly wrong hgb predictions on macOS arm64 (R-release on
  R-universe): `grow_tree` in the vendored `cpp/hgb.hpp` core read
  child node indices through a reference that `emplace_back`
  reallocation could invalidate, a heap-use-after-free confirmed
  under AddressSanitizer on the parity fixture. Child indices now
  live in locals and the node vector is reserved up front. The
  synced Python copy carries the same fix; predictions on
  platforms where the bug did not bite are unchanged (parity
  fixture max diff 0 before and after on Linux). R version bump
  only; Python stays 1.6.0 until the next joint release.

# kogumo 0.7.1

* Fix macOS compilation of the hgb binding: `src/hgb.cpp` now
  includes the C++ headers before the R headers, because R.h
  macro-defines `length` and that mangles libc++ standard headers
  included after it. R only; no Python change, no API change.

# kogumo 0.7.0

* Add vendored hgb.cpp histogram gradient boosting as an opt-in
  tree residual corrector: `kogumo_boost(residual = "hgb")` in R,
  `ResidualBoostingRegressor(residual_estimator="hgb")` in Python,
  behind the existing out-of-fold gate. Default stays
  self-boosting. One clean-room C++17 header (`cpp/hgb.hpp`,
  synced copies in both packages) is the whole implementation:
  255 value bins plus a missing bin, leaf-wise growth, L2
  regularization, shrinkage. No XGBoost, LightGBM, or CatBoost
  dependency, and no Rcpp: the binding is `.Call` over plain
  lists, so fitted objects survive saveRDS. `kogumo_hgb()` (R)
  and `HGBRegressor` (Python) expose it directly with identical
  defaults (max_iter 200, learning_rate 0.06, max_leaf_nodes 31);
  a shared fixture proves cross-language predictions agree to
  <1e-9. `kogumo_boost()` also gains a `shrinkage` argument
  mirroring Python. On the census income many-table testbed the
  gated tree corrector captured about six times the pinball gain
  of self-boosting (held-state pinball 0.17350 to 0.1707 vs
  0.17306); one gated round is the whole effect. Squared loss
  only, numeric features only. The package now compiles native
  code: C++17 compiler required (SystemRequirements), portable
  Makevars with OpenMP where available and a serial fallback on
  macOS. Python ships a compiled extension with
  platform-specific wheels.

# kogumo 0.6.1

* No R changes. Version bump to accompany Python 1.5.1, the PyPI
  release preparation of the Python package (`pip install kogumo`, with
  structured-data-models now taken from PyPI instead of a pinned
  git commit). The bundled skill now leads with `pip install
  kogumo` for Python; R install is unchanged.

# kogumo 0.6.0

* Add stage-3 diet training for a family of related tables that
  share a schema: `kogumo_diet(object, tables, target = ...,
  validation_tables = ..., static_cols = ...)` returns the updated
  `kogumo_fit` object with a `diet_history` list. Recommended
  defaults mirror Python exactly: full fine-tuning at `lr = 1e-4`
  for `steps = 450`, `context_size = 1024`, `query_size = 256`, and
  mixed donor context (`donor_frac = 0.5`), so static per-table
  spec columns vary inside the context and can be learned. Whole
  tables are held out for validation (`validation_tables`, else
  `val_table_frac = 0.2` split by table) and checkpoint selection
  uses normalized pinball on those tables. `n_seeds > 1` trains
  several seeds and weight-averages them (model soup);
  `temporal = TRUE` samples contiguous context blocks followed by
  the query block for time-ordered tables. Python gains the
  matching `diet_train()` and `KogumoRegressor.diet()`.
* Change single-table fine-tuning defaults in both languages:
  `lr` 1e-6 to 1e-5 (1e-6 was far too gentle to move the
  checkpoint), and checkpoint selection now defaults to
  `val_metric = "pinball"`, with `"rmse"` still available. Both
  validation metrics are recorded in `$finetune_history` either way.
* Fix LoRA wrappers in both languages so code that reads a wrapped
  layer's weight or bias directly sees the merged weight (base plus
  LoRA delta) and the base bias, instead of the frozen base weight.
* Document the diet recipe, evidence, and limits in the READMEs and
  the bundled `kogumo-regression` skill, with a new vignette,
  `vignette("diet", package = "kogumo")`, and a matching runnable
  Python smoke example at `python/examples/diet.py`.

# kogumo 0.5.0

* Ship a usage-facing agent skill inside the installed package:
  `kogumo-regression` teaches an agent harness how to solve
  regression problems with kogumo (tier choice, context semantics,
  honest evaluation, conformal intervals, ensembling, gated
  boosting, fine-tuning limits, explainability). Canonical source
  is `.agents/skills/kogumo-regression/` in the repository; the
  bundled copy under `inst/skills/` is generated by
  `scripts/sync_skills.py` and checked for drift.
* Add `kogumo_install_skills()` and `kogumo_skills_path()`: copy
  the bundled skill into a project's `.agents/skills/` on explicit
  call, or locate the bundled copy. No post-install hooks; a
  differing existing copy is refused unless `overwrite = TRUE`.
* Python gains the matching `install_skills()` and `skills_path()`,
  with the skill bundled as package data.
* Add root `AGENTS.md`: maintainer rules for the metarepo,
  including the Python/R parity rule and the skill sync rule. One
  general standard only, no vendor adapter files.

# kogumo 0.4.0

* Add explainability tools built for context models, in both
  languages. R gains `kogumo_importance()` (permutation importance
  with query, context, and both scopes: permuting query columns and
  permuting the stored context answer different questions),
  `kogumo_pdp()` and `kogumo_ale()` (median, mean, and interval
  width over a feature grid), `kogumo_context_influence()`
  (leave-block-out context shifts) and `kogumo_nearest_context()`,
  `kogumo_explain()` (local occlusion contributions, not Shapley
  values), and `kogumo_calibration()` (coverage overall and by
  predicted-median group, PIT summary, pinball by level). Tidy
  frames out, plain-sentence print methods.
* Add DALEX and iml adapters `kogumo_dalex()` and `kogumo_iml()`,
  Suggests only, with informative errors when the packages are not
  installed. Python gains the matching `permutation_importance()`,
  `partial_dependence()`, `ale()`, `context_influence()`,
  `nearest_context()`, `explain_prediction()`,
  `calibration_report()`, and `shap_predict_fn()` (a plain callable
  for shap explainers, no shap dependency), plus scikit-learn
  inspection compatibility through the estimator tags.
* Worked examples: `vignette("explainability", package = "kogumo")`
  and `python/examples/explainability.py`.

# kogumo 0.3.0

* Add readable extension interfaces in both languages. R gains
  pipe-friendly S3 wrappers over the functional cores:
  `kogumo_oof()` (honest out-of-fold predictions as a tidy frame,
  blocked folds for temporal data), `kogumo_conformal()` with
  interval prediction and a plain-sentence print method,
  `kogumo_ensemble()` (Caruana weights as a frame, weighted
  prediction), `kogumo_boost()` (gated residual boosting that
  explains refusals), and `kogumo_weights()`. No tidymodels or
  tibble hard dependency; tibble output when tibble is installed,
  data frame otherwise.
* Python gains the matching scikit-learn wrappers:
  `ConformalRegressor`, `CaruanaEnsemble`, and
  `ResidualBoostingRegressor`, all clone and pipeline safe with
  `use()` aliases. The functional cores
  (`conformal_cqr()`, `caruana()`, `boost_gate()`, and the
  `kogumo_` prefixed R equivalents) remain as the low-level layer.
* Examples and the extensions vignette now lead with the readable
  interfaces, functional cores shown after.

# kogumo 0.2.0

* Add `kogumo_finetune()`: adapt a published checkpoint to one
  labeled dataset in native R torch. Resampled context/query
  batches, pinball loss by default (`loss_type = "mse"` for a
  point-mean loss), best-validation weights restored, per-epoch
  validation RMSE in `$finetune_history`. Freeze modes
  `freeze = "none"`, `"head"`, `"icl"`, and `"lora"` (rank-4 LoRA
  on ICL MLP linears, merged back on return). Defaults mirror the
  Python package: `epochs = 75`, `iters_per_epoch = 10`,
  `lr = 1e-6`.
* Add teacher distillation to `kogumo_finetune()`: pass a larger
  tier fit as `teacher` to match its quantiles on the same
  batches, with `distill_alpha` weighting the distillation term.
  `x_unlabeled` adds semi-supervised rows the teacher labels from
  the labeled context, for label-scarce regimes.
* Add `kogumo_save_weights(object, path)`: write adapted weights
  as safetensors, reloadable through the existing `weights_path`
  argument of `kogumo_use()` / `kogumo_fit()`.
* Python/R feature parity: the Python package gains the extension
  functions R already had (`conformal_cqr()`,
  `conformal_mondrian()`, `caruana()`, `boost_gate()`,
  `boost_shrinkage()`, native numpy) and a `save_checkpoint()`
  helper; R gains the fine-tuning and distillation Python already
  had. Both packages now expose the same surface: use/fit,
  quantile prediction, fine-tuning, distillation, conformal
  calibration, Caruana selection, and gated boosting.
* Add vignettes: `extensions` (honest out-of-fold generation,
  boosting gate, Caruana weights, CQR and Mondrian coverage) and
  `finetune-distill` (freeze modes, teacher choice, saving and
  reloading adapted weights).

# kogumo 0.1.2

* Add `kogumo_use()` as an exact alias of `kogumo_fit()`. No
  parameters are trained; fitting stores context for in-context
  learning, so `use` is the more honest verb for a pretrained
  model. Matches `KogumoRegressor.use()` in the Python package.
  `kogumo_fit()` remains for convention, and both return the same
  `kogumo_fit` object.

# kogumo 0.1.1

* Fix reversed quantiles when the inference recipe flips the target
  sign for an estimator. Quantiles are now re-sorted after the
  inverse target transform, so combined quantile output is ascending
  and prediction intervals and coverage are correct. Median and mean
  predictions were unaffected. Adds a regression test with flipped
  and mixed estimator target signs.

# kogumo 0.1.0

* Full pure-R torch translation of the kogumo backbone: grouped
  Fourier cell embedding, interleaved induced column attention and
  row attention, ICL transformer, 99-quantile head. All six tiers,
  including the pico row projection.
* Inference recipe in native R: drop constant columns, standardize,
  per-estimator choice of identity, Yeo-Johnson power, robust scale,
  or rank Gaussian, sigma clipping, sign flips, latin column
  shuffles, 100-column selection, target standardize and flip,
  sorted trimmed estimator averaging.
* `kogumo_fit()` formula and data frame interfaces, `predict()`
  types numeric, median, and quantile.
* Safetensors weights loaded by exact checkpoint parameter name.
  Conversion script in tools/convert_checkpoint.py.
* Parity against Python on a fixed fixture: max absolute quantile
  difference under 1e-5 for every tier.
* Native extensions: Caruana ensemble selection, gated residual
  boosting, CQR and Mondrian conformal calibration.

