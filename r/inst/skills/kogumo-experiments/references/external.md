# The external lane: challengers, fairness, licenses

The loop has two lanes. The internal lane is kogumo setups only:
tiers, features, self/hgb gated boosting, ensembles, calibration,
conformal (kinds `tier`, `features`, `boost`, `ensemble`,
`conformal`, `calibration`). The dumb baseline (median/mean or
class prior, kind `baseline`) is the reference every delta is
measured against, not a competitor. Everything that is not
kogumo, ridge and logistic included, is the external lane and
records as kind `external`. A loop that tests ridge but no other
external model is not a fair comparison; it is an internal loop
with one guest. Either run the external lane properly or say the
loop was internal-only and ridge was not tested.

`report_facts.json` carries `best_internal`, `best_external`,
and `improvement_external_vs_internal` (positive means the best
external beats the best internal, in the metric's good
direction), computed by the harness in both languages. Report
best internal, best external, and the overall ship call
separately. If an external wins beyond noise, the report says so
plainly and kogumo is not shipped. Smallest-within-noise
steering applies across lanes: a tied external that is simpler
or cheaper ships over kogumo, and a tied kogumo tier ships over
a heavier external only when the steering says so.

## Fairness rules

- Same locked split. Every external record carries the session
  split fingerprint; the harness refuses mismatched rows. No
  external model gets its own friendlier validation set.
- Preprocessing, encoders, imputers, and target encodings fit on
  train/context rows only, for external and internal alike.
- Same feature set as the best internal setup, or the difference
  is a declared feature budget recorded in `config` (for example
  native categorical handling, or raw columns where kogumo got
  engineered ones). Undeclared feature advantages are how
  comparisons lie.
- Tuning counts. Every tuning trial is an experiment against
  the budget and is recorded. A tuned external against untuned
  kogumo, or tuned kogumo against default external, must be
  labeled as such in `config` and in the report. Library
  defaults with strong tuned-default designs (RealMLP-TD,
  CatBoost defaults) count as tuned-by-design; say so.
- Seconds recorded for every external record, fit plus predict,
  same as internal. Weight download time is recorded separately
  in `config` when it happens, not hidden and not charged twice.
- Failures and skips are records: status `failed` with the
  reason in `note` (not installed, license declined, download
  too large, user declined install, out of memory, class or row
  limit hit). A challenger that was considered and skipped stays
  visible on the leaderboard.
- Never install a heavy external package or download external
  weights without user approval. If it is already installed in
  the project, use it. Ask once, for the whole external lane,
  naming the packages, sizes, and licenses; do not ask per model.
- None of these are kogumo dependencies, in either package, and
  none get added to make the loop easier. The menu is knowledge,
  not a dependency list.

## Challenger menu

Run what the budget and the project allow: at minimum one
linear, one tree ensemble, and, when approved and feasible, one
tabular foundation model. Regression and classification variants
exist for most entries; Cubist is regression only.

| challenger | route | license and weights |
|---|---|---|
| ridge / logistic | Python scikit-learn `Ridge`, `LogisticRegression`; R `glmnet` | scikit-learn BSD-3-Clause; glmnet GPL-2. No weights. |
| HistGradientBoosting | Python scikit-learn `HistGradientBoostingRegressor` / `HistGradientBoostingClassifier`; R: no direct equivalent, use XGBoost/LightGBM/ranger | BSD-3-Clause. No weights. |
| RandomForest / ExtraTrees | Python scikit-learn; R `ranger` (random forest) | scikit-learn BSD-3-Clause; ranger GPL-3. No weights. |
| XGBoost | Python `xgboost`, R `xgboost` (CRAN) | Apache-2.0. No weights. |
| LightGBM | Python `lightgbm`, R `lightgbm` (CRAN) | MIT. No weights. |
| CatBoost | Python `catboost`; R `catboost` (not on CRAN, project binaries) | Apache-2.0. No weights. Native categorical handling is a feature-budget difference; declare it. |
| Cubist | R `Cubist` (`cubist()`), regression only | GPL-3, including the imported RuleQuest C code. No weights. Copyleft: fine to run and compare, do not vendor into Apache-2.0 code. |
| RealMLP | Python `pytabkit` (`RealMLP_TD_Regressor`, `RealMLP_TD_Classifier`) | Apache-2.0. No pretrained weights, trains on the table. Tuned defaults by design; label it. |
| EBM | Python `interpret` (`ExplainableBoostingRegressor`, `ExplainableBoostingClassifier`); R `interpret` | MIT. No weights. Glass-box GAM; the interpretability challenger. |
| AutoGluon | Python `autogluon.tabular` (`TabularPredictor`) | Apache-2.0 for AutoGluon itself; it trains and stacks other models, some with their own licenses, and its foundation-model presets pull external weights. Record preset, time limit, and member models; a stacked AutoML run is a budget line, not one experiment. |
| TabPFN | Python `tabpfn` (`TabPFNRegressor`, `TabPFNClassifier`) | Code Apache-2.0. Weights are licensed separately: TabPFN-2.5 and later weights are non-commercial (research, evaluation, internal benchmarking; no commercial or production use, no hosted service) and download is gated behind license acceptance; TabPFN-2 weights are Apache-2.0 with an added attribution requirement. State the exact version and weight license in `config`; a non-commercial-weights win is not a shippable win for a commercial user. |
| TabICLv2 | Python `tabicl` (`TabICLRegressor`, `TabICLClassifier`), v2 checkpoints are the default | BSD-3-Clause, code and checkpoints, commercial use allowed. Checkpoints download on first use. |
| Kumo Tabular Small | Python `structured-data-models` (`sdm.models.KumoTabular`, `size="small"`) | Code Apache-2.0; weights OpenMDW-1.1, commercial use allowed under that license. Kogumo does not redistribute these weights; they download from NVIDIA's release on first use. About 28M parameters against kogumo's 0.18M to 3.67M; record size and seconds, the comparison is accuracy at very different cost. |

Licenses above were checked against project sources when this
menu was written; licenses change between versions, so re-check
the installed version's license before a commercial ship call
and record the version in `config`.

## What fair looks like in the report

Best internal and best external named separately, each with
score, seconds, feature budget, and tuning label; the delta
between them in absolute units; skips and failures with
reasons; and one ship call that follows the steering. "Kogumo
beat ridge" with no tree or foundation-model challenger
attempted or skipped-with-reason is an internal result, and the
report labels it that way.
