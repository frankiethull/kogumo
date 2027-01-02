---
name: kogumo-experiments
description: Run a full experiment loop with kogumo in Python or R and report the best experiment: frame the task, lock the validation split, dumb baseline, internal lane (tier sweep, feature-engineering ideas one at a time, self vs hgb gated boosting, tier and boosted ensembles, calibration and conformal intervals or sets) against an external lane of named challengers (ridge, tree ensembles, RealMLP, EBM, TabPFN, TabICLv2, Kumo Tabular Small) under fairness rules, leaderboard, and a facts-backed report. Use when the user wants kogumo configurations compared, a QA or R&D sweep over tiers and setups, or the best kogumo experiment found for a table rather than a single fit. Covers regression (seven tiers, 99 quantiles) and classification (2 to 10 labels, nano and atto published).
---

# Running the kogumo experiment loop

This skill turns one kogumo fit into an honest search. The loop is
a graph, not a ladder: nodes produce experiments, edges loop back
when an idea fails or a gate refuses, and every experiment is
scored on the same locked validation rows, fixed before the first
one runs. The package harness (`start_experiment_session()` in
Python, `kogumo_experiment_session()` in R) enforces the
bookkeeping: split fingerprint, unique names, optional budget,
leaderboard, and `report_facts.json` so report numbers are
computed, not retyped.

Read `references/graph.md` for the node-by-node graph and stopping
rules, `references/external.md` for the external challenger lane,
its fairness rules, and per-model licenses, `references/recipes.md`
for runnable Python and R recipes, and `references/reporting.md`
before writing the report. For a
single fit instead of a search, use the `kogumo-regression` or
`kogumo-classification` skill; this loop builds on both.

Facts that bound the search: regression has seven tiers, micro
(3.67M), nano (2.22M), nano-v1.5 (2.22M, retrain), pico (0.72M), femto (0.40M), atto (0.35M,
distilled, the recommended starting tier), zepto (0.18M, distilled), each
predicting 99 quantiles at levels 0.01 to 0.99. Classification
supports 2 to 10 labels on a 10-class head; nano and atto
classification weights are published and download by default.
Nano and atto classification benchmark evidence is pilot only
(3 TabArena datasets, 30 splits each, per tier); never present
either pilot, or stub backend numbers, as full benchmark
performance. Weights download
once from Hugging Face and cache locally; the table itself never
leaves the machine.

## Fixed, tunable, anti-pattern

Fixed, because changing them breaks the comparison:

- The validation rows and the primary metric, locked and
  fingerprinted before experiment one. Every successful record
  must pass `fingerprint=split_fingerprint(validation_ids)`
  (Python) or `fingerprint = kogumo_split_fingerprint(val_ids)`
  (R); a missing or mismatched fingerprint is refused by the
  harness. Do not work around the refusal.
- The dumb baseline runs first, on the same rows. It is the
  reference, not a competitor; ridge and logistic are external
  challengers (kind `external`), never baseline rows.
- Two lanes, reported separately: internal kogumo setups and
  external challengers, same locked split, same or declared
  feature budget, tuning trials counted and labeled. A loop that
  tests ridge but no other external model is internal-only and
  must be labeled that way.
- One idea at a time. A record that changes tier, features, and
  boosting together teaches nothing about which change helped.
- The locked test set is touched once, at the end, by the winning
  setup only. Selection, calibration, and thresholds never see it.
- Boosting is gated and single-pass. A refusing gate is a result,
  not an obstacle; do not iterate rounds or override the gate.

Tunable, starting points to A/B on the locked split: tier, context
size, `num_estimators`, `oof_num_estimators`, seed, feature set,
ensemble members,
calibration method, conformal alpha. Keep a change only when it
beats the current best by more than noise (see stopping rules).

Anti-patterns, do not do these:

- Fitting encoders, imputers, target encodings, or lookup
  aggregates on all rows including validation or test. Fit inside
  the context or training fold only.
- Shuffling temporal or grouped data into random folds. Blocked or
  grouped splits, matching deployment, or every number chases the
  leak.
- Scoring the ensemble, calibrator, or threshold on rows that
  selected it. Out-of-fold predictions select; a separate
  calibration split calibrates; the test set confirms once.
- Reporting accuracy under class imbalance, coverage without
  width, or AUC as proof probabilities are usable.
- Declaring a winner inside seed noise. Refit with a second seed
  before claiming a small improvement.

## The loop

### 0. Frame before starting

Agree with the user, or state your defaults plainly: task
(regression or classification, label count), target, primary
metric and direction (RMSE or pinball for regression, log loss
for classification unless costs say otherwise), deployment split
shape (iid, temporal, grouped), budget (max experiments, wall
clock), what a win is worth (accuracy first, or smallest tier
within noise of best), and the external-lane decision:
internal-only, core externals, or full externals (strong plus
TFM). Default proposal: core on, strong/TFM only when already
installed or the user approves install and weight download.
Record the decision as a steering note (`external lane: core`
and so on). Record user facts and directions as
steering notes on the session; they are part of the experiment
record, and later steering mid-loop is appended, never edited in.

Inspect the table first: shape, types, missingness, leakage
columns, identifiers, time or group structure, target skew or
class counts. Features must be numeric; encode categoricals inside
the training fold only.

### 1. Lock the split, start the session

Split three ways when data allows: context/train, validation (the
locked selection rows), and a final test set. Calibration gets
its own slice of train or its own split, separate from validation
selection rows. Fingerprint the validation row ids and start the
session before any model runs. Python:
`start_experiment_session()`, `split_fingerprint()`. R:
`kogumo_experiment_session()`, `kogumo_split_fingerprint()`. The
schema is shared, so a session started in one language accepts
records from the other.

### 2. Dumb baseline first

Median or mean for regression, class prior for classification.
Record as kind `baseline`. This row is the reference, not a
competitor: every later claim is a delta against it, in absolute
units. Ridge and logistic do not belong here; they are external
challengers and record in the external lane (step 6). If nothing
beats the baseline, the loop's answer is the baseline; report
that plainly instead of dressing up the best kogumo row.

### 3. Tier sweep, smallest first

Regression: zepto, atto, femto, pico, nano, micro, stopping when
the budget or the noise floor says stop; atto at
`num_estimators=8` with context cap 16384 is the recommended
starting configuration (the API default tier is zepto), zepto caps at 8192, the rest at 4096.
Compare tiers at equal `num_estimators` and seed or the
comparison is confounded. Record seconds and context rows used;
a tier that wins by noise at ten times the cost is a tradeoff to
report, not a winner. Classification: sweep atto then nano, both
published and downloading by default. Sweep context
size and balanced context before reaching for training adapters.

### 4. Feature engineering, one idea at a time

Each idea is its own experiment against the current best setup:
lookup-table joins (as-of the prediction time, never future rows),
datetime parts and lags, interactions and ratios, missingness
indicators, categorical encodings fit in-fold, target transforms
with the inverse applied before scoring on the original scale.
Record the idea in `config` so the leaderboard reads as a lab
notebook. A feature that helps one tier may not help another;
when it wins, re-check the neighboring tier before stacking more
ideas on top. Failed ideas stay on the leaderboard with their
note; deleting failures is how loops lie.

### 5. Self vs hgb gated boosting

Two correctors, same gate. Self-boosting is the default: kogumo
corrects its own out-of-fold residuals (`ResidualBoostingRegressor`
with no `residual_estimator` in Python, `kogumo_boost()` with
`residual = "self"` in R). The hgb corrector is opt-in for
accuracy (`residual_estimator="hgb"`, `residual = "hgb"`): the
vendored histogram gradient boosting tree learner, which captured
about six times the pinball gain of self-boosting on the census
income many-table testbed. The model becomes kogumo plus trees;
say so. Classification mirrors this in log-odds space:
`LogOddsBoostingClassifier` (`residual="self"` or `"hgb"`) and
`kogumo_boost_classifier()`. Multiclass hgb is one-vs-rest
logistic boosters renormalized by softmax, not a joint softmax
booster.

Run both when budget allows, record gate verdict, residual
correlation or OOF log loss, shrinkage, and seconds for each.
When the gate refuses, record the refusal as the experiment
result and loop back to features or ensembles; boosting past a
closed gate, especially on temporal data, is leak-chasing. One
gated round is the whole effect; second rounds anti-correlate on
the measured testbeds.

### 6. External lane: named challengers, fair or labeled

Everything that is not kogumo records as kind `external`:
in tiers: core (ridge/logistic, ElasticNet,
HistGradientBoosting, RandomForest/ExtraTrees or ranger, SVM,
KNN, kernel ridge/GP for small n), strong tabular (XGBoost,
LightGBM, CatBoost, Cubist, RealMLP, TabM, ModernNCA, EBM,
AutoGluon), and TFM externals (TabPFN, TabICLv2, Kumo Tabular
Small), chosen along the TabArena accuracy-vs-time Pareto
front. The menu, routes, and
licenses are in `references/external.md`; read it before running
this node, especially the weight licenses (TabPFN-2.5+ weights
are non-commercial, Kumo weights are OpenMDW-1.1, TabICLv2 is
BSD-3-Clause). Honor the framing decision: internal-only means no external
records except the recorded opt-out, and the ship call is
labeled internal-only; core means at minimum one linear and one
tree challenger when budget allows; full adds strong and
foundation-model challengers the user approved. Never install a heavy
external package or download external weights without user
approval; ask once for the whole lane. Skips and failures record
as failed experiments with the reason. Fairness: same locked
split fingerprint, preprocessing fit on train/context rows only,
same feature set as the best internal setup or a declared
feature-budget difference in `config`, tuning trials counted
against the budget and labeled (tuned external vs untuned
kogumo, or the reverse, is stated, never implied), seconds
recorded. The harness reports `best_internal`, `best_external`,
and `improvement_external_vs_internal`; if an external wins
beyond noise, kogumo is not shipped, and smallest-within-noise
steering applies across lanes.

### 7. Ensembles: tiers, boosted members, diversity

Caruana greedy selection on honest out-of-fold predictions:
`CaruanaEnsemble` and `CaruanaClassifier` in Python,
`kogumo_ensemble()` and `kogumo_ensemble_classifier()` in R.
Candidates: tiers, context variants, the self-boosted and
hgb-boosted setups, and external members (ridge, a tree model)
recorded as ensemble members, not as external-lane rows. Diversity
beats another near-identical tier. Regression ensembles average
quantile matrices column by column; classification ensembles
average probabilities and select by log loss (or OvR AUC when
ranking is the stated goal). The fold strategy must match the
split: blocked or grouped folds for temporal or grouped data, or
selection chases leaked neighbors. A boosted member inside the
ensemble multiplies cost by the ensemble fold count (its own OOF
gate runs per ensemble fold); budget that node explicitly and
drop the boosted member first when time is tight. Record member
weights; a zero-weight member added nothing given the others, however good
it looked alone. An ensemble of boosted members is a candidate
like any other; it earns its place on OOF score, not on
complexity.

### 8. Calibration and conformal, after ensembling

Calibrate the winning setup, not every candidate. Regression:
`ConformalRegressor` or `kogumo_conformal()`, CQR first, Mondrian
when miscalibration varies by predicted level. The wrappers split
calibration rows by shuffle; for temporal or grouped data that
leaks regime neighbors, so supply an explicit calibration block
(R `kogumo_conformal(calibration = ...)`) or use the functional
core (`conformal_cqr()` in Python) on a held-out block that
resembles the prediction period. Report coverage
and mean width before and after, at the stated alpha; coverage
without width is meaningless, and the guarantee is marginal, not
per-row. Classification: probability calibration first
(`CalibratedClassifier`, `kogumo_calibrate_classifier()`; auto
selection by cross-fitted log loss), then APS or RAPS conformal
sets (`ConformalClassifier`, `kogumo_conformal_classifier()`)
reporting coverage and mean set size together, per-class coverage
for rare classes. Thresholds and cost decisions come after
calibration, tuned on calibrated probabilities
(`threshold_tune()`, `expected_cost_predict()`;
`kogumo_threshold_tune()`, `kogumo_expected_cost_predict()`).
Calibration rows are never selection rows and never test rows.

### 9. Report the best, confirm once

`write_experiment_report()` in Python, `kogumo_experiment_report()`
in R, writes `leaderboard.md` and `report_facts.json`. Report
from the facts: best internal, best external, and the overall
ship call separately, delta against the baseline and against
the best single tier, gate verdicts,
ensemble weights, coverage and width or set size, seconds, and
what was not tried. Then score the winning setup once on the
locked test set and record that as a separate confirmation, not
a leaderboard row. If the test score contradicts the validation
ranking, say so; do not loop back and re-select on test.

## Budget and stopping rules

- Set `max_experiments` when the user gives a budget; the harness
  enforces it and failures count. Without a stated budget, propose
  one (a tier sweep plus a handful of ideas is usually 10 to 25
  experiments) and stop when it is spent.
- Stop a branch when two consecutive ideas fail to beat the
  current best by more than noise: roughly, an improvement smaller
  than the seed-to-seed spread or the validation standard error of
  the metric difference is not an improvement.
- Validation reuse overfits: the more experiments scored on the
  same rows, the more the best score is selection bias. Past a
  few dozen experiments, treat the leaderboard as a shortlist and
  let the locked test, touched once, arbitrate.
- Cheapest first within each node: smaller tiers, fewer
  estimators for screening, full configuration for finalists.
  Record seconds so cost is part of every comparison.

## Modes

User-problem mode: the loop above, steered by the user's facts,
ending in a deployable setup and a report. QA/R&D mode: same
loop, but the deliverable is evidence about kogumo itself (tier
ordering, gate behavior, calibration on trap-laden data), the
dataset is chosen to stress a claim, and a result where kogumo
loses to the baseline is a successful experiment. State the mode
in the session steering notes. In both modes, reject kogumo when
the baseline or an external challenger wins beyond noise; the
loop exists to find that out honestly.

## Reporting checklist

- Task, metric, direction, split design, validation and test
  sizes, split fingerprint.
- Baseline score and the best experiment's absolute delta against
  it, plus delta against the best single tier.
- Best internal and best external separately, with feature
  budget and tuning labels, external skips with reasons, and
  whether the loop was full external-lane or internal-only.
- Tier, context rows and truncation, `num_estimators`,
  `oof_num_estimators` (state inherit explicitly when the default
  held-constant protocol was used), seed, and seed spread for
  close calls.
- Feature ideas tried, including failures, one line each.
- Boosting: self vs hgb, gate verdict, shrinkage, seconds.
- Ensemble members and weights, fold strategy.
- Calibration method; coverage with width (regression) or
  coverage with set size (classification), before and after.
- Locked test confirmation score, scored once.
- What was not tried, what was not verified, and any pilot or
  stub labeling that applies.
