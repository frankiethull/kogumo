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

## Opt in or out, decided at framing

The external lane is an agent/user decision made at the framing
node and recorded on the session as a steering note, one of:

- `external lane: internal-only` (opted out),
- `external lane: core` (cheap, commonly installed challengers),
- `external lane: full` (core plus strong tabular and TFM
  challengers).

Default proposal when the user has not said: core externals on;
strong and TFM challengers only when already installed in the
project, or the user approves the install and any weight
download. Ask once, naming packages, sizes, and licenses; the
answer is steering, appended never edited. If externals are
declined, record the opt-out as a failed `external` record with
the reason (for example `external-optout`, note "skipped: user
declined external lane"), and the report labels the ship call
internal-only, not overall best. An internal-only loop also does
not test ridge: ridge without the lane is the unfair middle
ground this design exists to prevent.

## Challenger menu, tiered

Menu shape follows the TabArena accuracy-vs-time Pareto picture:
TFMs lead on accuracy, tuned trees and RealMLP/TabM are the
strongest trained models, EBM and CatBoost sit at the fast
inference end, and cheap classical models anchor the sanity
floor. Every entry earns its place by Pareto position, distinct
inductive bias, or cheap sanity floor, stated in one line.
Regression and classification variants exist unless noted.

### Core externals (cheap, commonly installed)

| challenger | route | why | license and weights |
|---|---|---|---|
| ridge / logistic | Python scikit-learn `Ridge`, `LogisticRegression`; R `glmnet` | Linear sanity floor; wins outright on log-linear tables. | scikit-learn BSD-3-Clause; glmnet GPL-2. No weights. |
| ElasticNet | Python scikit-learn `ElasticNet`, `LogisticRegression` with elastic-net penalty; R `glmnet` | Sparse linear variant for wide, correlated tables. | BSD-3-Clause; glmnet GPL-2. No weights. |
| HistGradientBoosting | Python scikit-learn; R: use XGBoost/LightGBM/ranger | Fast histogram trees already in sklearn; near-Pareto at zero install cost. | BSD-3-Clause. No weights. |
| RandomForest / ExtraTrees | Python scikit-learn; R `ranger` | Bagged trees, robust default, strong on small noisy tables. | scikit-learn BSD-3-Clause; ranger GPL-3. No weights. |
| SVM (RBF) | Python scikit-learn `SVR`, `SVC`; R `e1071` if installed | Kernel margin bias, distinct from trees and linear; strong on small smooth tables. Scaling required; roughly O(n^2) in rows, so skip or subsample past roughly 10k-20k rows and record that. | scikit-learn BSD-3-Clause. No weights. |
| KNN | Python scikit-learn `KNeighborsRegressor`, `KNeighborsClassifier`; R `class`/`FNN` if installed | Pure locality floor; exposes whether neighbors carry signal at all. Scaling required, degrades in high dimensions. | BSD-3-Clause. No weights. |
| kernel ridge / Gaussian process | Python scikit-learn `KernelRidge`, `GaussianProcessRegressor` (regression; GP classification exists) | Small-n smooth-function bias with native uncertainty for GP. O(n^3); small tables only, record the row cap. | BSD-3-Clause. No weights. |

### Strong tabular (trained models, install may be needed)

| challenger | route | why | license and weights |
|---|---|---|---|
| XGBoost | Python `xgboost`, R `xgboost` (CRAN) | TabArena top-tier tuned trees. | Apache-2.0. No weights. |
| LightGBM | Python `lightgbm`, R `lightgbm` (CRAN) | Fastest strong boosting; TabArena top-tier after ensembling. | MIT. No weights. |
| CatBoost | Python `catboost`; R `catboost` (not on CRAN, project binaries) | Best single tuned model on TabArena-v0.1; fast inference end of the Pareto front. Native categorical handling is a feature-budget difference; declare it. | Apache-2.0. No weights. |
| Cubist | R `Cubist` (`cubist()`), regression only | Rule-plus-linear bias nothing else on the menu has. | GPL-3, including imported RuleQuest C code. No weights. Copyleft: run and compare, do not vendor into Apache-2.0 code. |
| RealMLP | Python `pytabkit` (`RealMLP_TD_Regressor`, `RealMLP_TD_Classifier`) | Strongest tuned-default MLP; TabArena top-tier trained model. | Apache-2.0. No pretrained weights. Tuned defaults by design; label it. |
| TabM | Python `pytabkit` (`TabM_D_Regressor`, `TabM_D_Classifier`) | Parameter-efficient MLP ensemble; top TabArena-v0.1 model after ensembling. | Apache-2.0 (pytabkit). No pretrained weights. |
| ModernNCA | Python via LAMDA-Tabular TALENT; no sklearn-style estimator verified | Deep neighbor-embedding bias; first in classification across TALENT's 300 datasets. Use only when already in the project; do not invent an import. | TALENT MIT. No pretrained weights. |
| EBM | Python `interpret` (`ExplainableBoostingRegressor`, `ExplainableBoostingClassifier`); R `interpret` | Glass-box GAM at the fast-inference Pareto end; the interpretability challenger. | MIT. No weights. |
| AutoGluon | Python `autogluon.tabular` (`TabularPredictor`) | Stacked AutoML system reference, not a single model. | Apache-2.0 for AutoGluon itself; member models and foundation presets carry their own licenses and weight downloads. Record preset, time limit, members; it is a budget line, not one experiment. |

### TFM externals (pretrained weights, approval always)

| challenger | route | why | license and weights |
|---|---|---|---|
| TabPFN | Python `tabpfn` (`TabPFNRegressor`, `TabPFNClassifier`) | Current TabArena accuracy leader; the bar a TFM claim must clear. | Code Apache-2.0. Weights separate: TabPFN-2.5 and later non-commercial (research, evaluation, internal benchmarking; no commercial/production, no hosted service), download gated by license acceptance; TabPFN-2 weights Apache-2.0 plus attribution. State version and weight license in `config`; a non-commercial-weights win is not a shippable commercial win. |
| TabICLv2 | Python `tabicl` (`TabICLRegressor`, `TabICLClassifier`), v2 default | Fast end of the TFM Pareto front, commercial-clean. | BSD-3-Clause code and checkpoints. Downloads on first use. |
| Kumo Tabular Small | Python `structured-data-models` (`sdm.models.KumoTabular`, `size="small"`) | The upstream kogumo is a little sibling of; accuracy at about 28M parameters vs kogumo 0.18M-3.67M, record size and seconds. | Code Apache-2.0; weights OpenMDW-1.1, commercial use allowed under that license. Kogumo does not redistribute these weights; they download from NVIDIA's release on first use. |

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
