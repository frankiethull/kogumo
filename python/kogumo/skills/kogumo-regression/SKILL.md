---
name: kogumo-regression
description: Use kogumo, tiny pretrained tabular foundation models, to solve tabular regression problems in Python or R, especially when prediction intervals or quantile forecasts matter, data is small to medium, or a strong no-training baseline is needed. Covers tier choice, context semantics, honest evaluation, conformal intervals, ensembling, gated boosting, fine-tuning limits, stage-3 diet training on a family of related tables, and explainability. For classification up to 10 labels, use the kogumo-classification skill.
---

# Solving regression problems with kogumo

Kogumo is a suite of tiny pretrained tabular foundation models
(0.18M to 3.67M parameters) for regression. Each tier predicts 99
quantiles of the target (levels 0.01 to 0.99) in one in-context
forward pass. There is no per-dataset training in normal use: labeled
rows are handed to the pretrained checkpoint as context, and query
rows are predicted against that context. Python and R packages expose
the same feature surface. Code and weights are Apache-2.0; weights
download from Hugging Face on first use and cache locally.

Read `references/tiers.md` for tier choice, `references/api.md` for
the full API cheatsheet in both languages, and
`references/pitfalls.md` before reporting results.

## When kogumo fits, and when it does not

Good fit:

- Tabular regression with numerical features, roughly tens to tens of
  thousands of labeled rows.
- You need prediction intervals or a full predictive distribution,
  not just a point forecast.
- You want a strong baseline with no training loop, no tuning, and
  fast iteration, or a diverse member for an ensemble.
- Small data, where gradient boosting overfits or needs heavy tuning.

Poor fit:

- Classification. Use the kogumo-classification skill and the
  classification head (up to 10 labels); do not threshold the
  regression median and call it a classifier.
- Text, image, or sequence inputs. Features must be numerical;
  encode categoricals yourself first (one-hot or target encoding
  computed inside the training fold only).
- Very large tables where a tuned gradient boosting model trained on
  all rows will usually win and context caps (4096 to 16384 rows,
  tier dependent) would throw away most of the data.
- Problems where the target relationship is known to be simple and
  linear and a ridge regression already matches everything. Run the
  dumb baseline first and find out.

## Workflow

### 1. Inspect the table before modeling

- Shape, feature types, missingness. Python accepts NaN in X;
  still check whether missingness is informative or a data bug.
- Target distribution: skew, outliers, censoring, repeated values.
  Heavy skew may justify modeling a transformed target, but evaluate
  on the original scale.
- Leakage: any feature that would not exist at prediction time, IDs
  that encode the target, aggregates computed over the full dataset
  including test rows. Remove or recompute inside folds.
- Structure: time order, groups (same entity in many rows), sites,
  regimes. This decides the split in step 2.

### 2. Split the way deployment will look

- Independent rows: random split or shuffled K-fold.
- Time-ordered data: blocked split, train on the past, test on the
  future. Never shuffle temporal data; shuffled folds leak regime
  neighbors across the boundary and every diagnostic chases the leak.
- Grouped data: split by group so no entity appears on both sides.
- Keep a final held-out test set that no decision touches. Tune and
  compare on validation or out-of-fold predictions only.

### 3. Run a dumb baseline first

Median or mean predictor, then ridge regression. Report kogumo
against these, in absolute units. If kogumo does not beat ridge on
your split, say so plainly and consider ensembling instead of
declaring victory.

### 4. Choose a tier

Default to **atto** (0.35M, distilled): near the accuracy of the
largest tier at a tenth of the size, recommended configuration
`num_estimators=8` with context cap 16384 rows. Use **micro** or
**nano** when accuracy matters most and latency is free, **zepto**
(0.18M) when size or speed dominates, for example many repeated
predictions. See `references/tiers.md` for the full table and
measured benchmark ratios. Context is capped per tier (zepto 8192,
atto 16384, others 4096; most recent rows kept), overridable in
both languages with `context_size=` / `context_size =`. If your training set is far above the
cap, order rows so the most relevant or most recent survive, and
say that truncation happened when you report results.

### 5. Predict: context in, quantiles out

`use()` and `fit()` are the same operation. Nothing trains; the
labeled rows become context. `use` is the honest verb, `fit` is the
name scikit-learn and R tooling calls.

Python:

```python
import numpy as np
from kogumo import KogumoRegressor

model = KogumoRegressor(tier="atto", num_estimators=8, random_state=0)
model.use(X_train, y_train)                 # store context, no training
pred = model.predict(X_test)                # median of the 99 quantiles
q = model.predict_quantiles(X_test)         # [n_test, 99], levels 0.01..0.99
lo, hi = q[:, 9], q[:, 89]                 # p10 and p90, 0-based columns
```

R:

```r
library(kogumo)

model <- kogumo_use(y ~ ., data = train, tier = "atto",
                    num_estimators = 8, seed = 0)
pred <- predict(model, new_data = test, type = "median")   # q050
q <- predict(model, new_data = test, type = "quantile")    # q001..q099
lo <- q[, "q010"]; hi <- q[, "q090"]                      # p10 and p90
```

Two cross-language traps: quantile column arguments are 0-based in
Python (`lower=9, upper=89`) and 1-based in R (`lower = 10,
upper = 90`), and point prediction defaults differ. Python
`predict()` returns the median. R `predict(type = "numeric")`
returns the mean over quantiles; ask for `type = "median"` to match
Python. State which point prediction you report.

Install, if the package is missing. Python, from PyPI:

```bash
pip install kogumo
```

CPU-only users should install the CPU build of torch first to avoid
the multi-GB CUDA stack:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

R, from the repository:

```r
remotes::install_github("frankiethull/kogumo", subdir = "r")
```

First use of R torch downloads libtorch via `torch::install_torch()`.
Weights for all tiers download once from Hugging Face and cache.

### 6. Evaluate honestly

On held-out data only, report all of:

- Point accuracy: RMSE and MAE of the median (or mean, stated),
  next to the ridge and median baselines, in absolute units.
- Quantile quality: mean pinball loss across the 99 levels, or at
  the levels the decision actually uses.
- Interval calibration: empirical coverage of the p10-p90 interval
  against its 0.80 nominal level, and mean interval width. Coverage
  without width is meaningless; a wide interval always covers.
- Seed spread: predictions depend on the inference recipe seed.
  Refit with a second seed before claiming a small improvement is
  real. Differences inside seed noise are not differences.

```python
y = np.asarray(y_test)
rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
mae = float(np.mean(np.abs(pred - y)))
coverage = float(np.mean((y >= lo) & (y <= hi)))
width = float(np.mean(hi - lo))
print(f"RMSE {rmse:.3f}  MAE {mae:.3f}  "
      f"p10-p90 coverage {coverage:.3f} (nominal 0.80)  width {width:.3f}")
```

## Intervals you can defend: conformal calibration

Raw quantiles are often miscalibrated on a new domain; coverage on
held-out data is the evidence, not the nominal level. When coverage
is off, conformalize. `ConformalRegressor` (Python) and
`kogumo_conformal()` (R) hold out a calibration split themselves,
so the base model never sees calibration rows as context.

- CQR: one correction for all rows. Start here.
- Mondrian: one correction per predicted-median group. Use when
  miscalibration varies with the predicted level and calibration
  data is plentiful enough per group.
- Calibration data must match deployment. For temporal data,
  calibrate on the most recent block, not a shuffled sample.
- Report coverage and width before and after, on the test set.
  Conformal guarantees are marginal, not per-row; do not promise
  conditional coverage.

Python:

```python
from kogumo import ConformalRegressor, KogumoRegressor

cal = ConformalRegressor(
    estimator=KogumoRegressor(tier="atto", num_estimators=8, random_state=0),
    alpha=0.2, method="cqr", random_state=0,
).use(X_train, y_train)
lo, hi = cal.predict_interval(X_test)       # nominal 80% interval
```

R:

```r
cal <- model |> kogumo_conformal(calibration = cal_data, alpha = 0.2,
                                 method = "cqr")
predict(cal, new_data = test, type = "interval")
```

## Escalation ladder, in order

Do not jump straight to fine-tuning. Each rung needs out-of-fold
evidence that it helped on your split.

1. **More context or a bigger tier.** Cheapest wins first: raise
   `num_estimators`, use the full context cap, try micro.
2. **Ensemble.** `CaruanaEnsemble` (Python) and `kogumo_ensemble()`
   (R) do greedy ensemble selection on honest out-of-fold
   predictions. Candidates can be kogumo tiers, context variants,
   ridge, trees, any sklearn regressor in Python. Diversity helps
   more than another near-identical tier. Pass a blocked splitter
   for temporal data; the wrappers accept `cv=` in Python and
   `kogumo_oof()` builds blocked folds in R.
3. **Gated residual boosting.** `ResidualBoostingRegressor` (Python)
   and `kogumo_boost()` (R) fit a booster on out-of-fold residuals
   only when the gate passes: residual correlation strong enough
   that boosting is expected to help, with shrinkage applied. When
   the gate refuses, read `gate_` (Python) or the print verdict (R)
   and accept the refusal. Boosting past a closed gate on temporal
   data is how leak-chasing starts. Default corrector is kogumo
   itself; `residual_estimator="hgb"` (Python) or
   `residual = "hgb"` (R) swaps in the vendored histogram gradient
   boosting tree corrector, which captured about six times the
   pinball gain of self-boosting on the census income many-table
   testbed (held-state pinball 0.17350 to 0.1707 vs 0.17306).
   Opt-in, because the model becomes kogumo plus trees. One gated
   round is the whole effect; do not iterate rounds.
4. **Fine-tune or distill.** Only for repeated related tables, a
   stable domain shift, or compressing a larger tier into a smaller
   one with a teacher. On a single dataset, fine-tuning gains are
   typically small and seed-noisy, and the best-validation restore
   often returns something close to the starting checkpoint. That
   is the method working as designed, not a bug to tune around.
   If you fine-tune: multiple seeds, held-out comparison against
   the frozen checkpoint, and check you did not destroy interval
   calibration. Defaults in both languages are `lr=1e-5` and
   pinball checkpoint selection (`val_metric="pinball"`, RMSE
   still available); 1e-6 was far too gentle to move the
   checkpoint. Python `finetune(model, X, y, freeze=..., teacher=...,
   X_unlabeled=...)`, R `kogumo_finetune(object, ...)`, save adapted
   weights with `save_checkpoint()` / `kogumo_save_weights()`.
5. **Stage-3 diet, only for a family of tables.** Many related
   tables sharing a schema, and deployment on new tables from
   that family. See the next section; it is not a stronger
   version of single-table fine-tuning.

## Stage-3 diet training: many related tables

When to use it: you have tens of tables at minimum (hundreds is
better) that share a schema, for example stations in a
bike-share system, survey areas in a census release, or stores
in a retail chain, and you will predict on new tables from the
same family. A diet continues training the checkpoint on that
family so it specializes, while staying an in-context model:
new tables still supply context rows at prediction time. When
not to use it: one table (fine-tune instead), a handful of
tables (stay zero-shot, spend context), tables with different
schemas or unrelated target relationships, or no way to hold
out whole tables for validation. Without held-out tables there
is no honest gate and the diet is a guess.

Recipe, defaults identical in both languages and experimentally
recommended: full fine-tuning, `lr=1e-4`, `steps=450`,
`context_size=1024`, `query_size=256`, `donor_frac=0.5`,
`val_table_frac=0.2`, `eval_every=50`, `seed=0`, `n_seeds=1`,
`temporal=False` (R `temporal = FALSE`). Dose is the whole
game: gentle rates near 1e-6 to 2e-6 under-dose by roughly
50x and barely move the checkpoint, 1e-3 breaks it, and LoRA or
partial fine-tuning underperformed full fine-tuning in package
experiments. Validate `lr` around 1e-4 on held-out tables for a
new family. Do not carry the diet dose into single-table
fine-tuning; that default stays `lr=1e-5`.

Mixed donor context is required for static specs. A per-table
spec column (capacity, coordinates, region code) is constant
inside one table, and constant columns carry no signal. Each
episode fills half the context with donor blocks from other
tables, so specs vary inside the context while query rows stay
on the target table. Declare spec columns with `static_cols`;
`donor_frac=0` with static columns is refused. Mixing donor
context into a frozen checkpoint gave no gain in experiments:
the gain comes from training with mixed context, not from
serving mixed context. For time-ordered tables set
`temporal=True` / `temporal = TRUE` so episodes take a
contiguous context block followed by the query block. With
compute budget, `n_seeds=3` trains three seeds and
weight-averages them (model soup), which beat every single
seed in the census test.

Python:

```python
from kogumo import KogumoRegressor

model = KogumoRegressor(tier="zepto", num_estimators=8)
# tables / validation_tables: lists of DataFrames sharing a
# schema, each containing "target", or (X, y) tuples.
model.diet(tables, target="target",
           validation_tables=validation_tables,
           static_cols=["capacity", "latitude", "longitude"])
hist = model.diet_history_
print(hist["initial_val_pinball"], hist["best_val_pinball"],
      hist["best_step"], hist["soup_val_pinball"])
model.use(X_new_table, y_new_table)
pred = model.predict(X_query)
```

Low level: `diet_train(model, tables, target=...,
validation_tables=..., static_cols=...)` on a
`NanoKumoTabular` checkpoint returns `(model, history)`;
persist with `save_checkpoint(model, path)`.

R:

```r
library(kogumo)

base <- kogumo_use(target ~ ., data = tables[[1]], tier = "zepto",
                   num_estimators = 8)
adapted <- kogumo_diet(base, tables = tables, target = "target",
                       validation_tables = validation_tables,
                       static_cols = c("capacity", "latitude",
                                       "longitude"))
adapted$diet_history$initial_val_pinball
adapted$diet_history$best_val_pinball
adapted$diet_history$best_step
kogumo_save_weights(adapted, "kogumo-zepto-diet.safetensors")
new_fit <- kogumo_use(target ~ ., data = new_table, tier = "zepto",
                      num_estimators = 8,
                      weights_path = "kogumo-zepto-diet.safetensors")
predict(new_fit, new_data = query, type = "quantile")
```

Held-table evaluation. Split by table, never by row: row splits
leak table identity. Prefer explicit `validation_tables` that
look like deployment (a whole city, a whole region held out);
otherwise 20% of tables are split off by table. Checkpoint
selection is normalized pinball on validation tables at step 0,
every 50 steps, and at the end, so returned weights are never
worse on validation than the base checkpoint. That guarantee
is about validation, not deployment: keep a final set of
tables untouched by training and by dose selection, and judge
there. Report base vs diet pinball in absolute units, seed
spread, coverage and width, any aggregate metric the decision
uses (a total over a whole held-out group can fail to improve
while per-table pinball improves), and a generic-task check if
forgetting matters.

Evidence to calibrate expectations: bike-share stations with a
held-out city, pinball 0.3246 to 0.3162 (zepto) and 0.3241 to
0.3175 (atto), aggregate city total not improved, static specs
tied no-specs. Census survey areas with held-out states, zepto
0.1764 base to 0.1737 at `lr=1e-4` (mean of 3 seeds, sd
0.0001), soup 0.1735, gentle `lr=2e-6` only 0.1759, specs
helped. Real, modest, family-dependent.

Kill criteria, decide before training: abandon the diet and
keep the base checkpoint if held-out-table pinball does not
beat base by more than seed spread, if `best_step` is 0, if
the aggregate metric you care about does not improve, if
coverage on held-out tables worsens, or if a generic task
regresses. A refused diet is a result, like a refused boost.

Pitfalls specific to diets: training on tables that include
the deployment group and then claiming held-out performance;
tuning dose on the final test tables; declaring static specs
but serving context from one table only and expecting spec
effects at query time without donor variation in training;
comparing diet pinball against a base checkpoint evaluated
with a different context size or estimator count; saving over
the only copy of the base checkpoint. See
`references/pitfalls.md`.

## Explainability, with limits

Native tools exist in both languages: permutation importance with
query scope (permute query columns), context scope (permute the
stored context and refit), or both; partial dependence and ALE;
context influence and nearest context rows; local occlusion
explanations; calibration reports. Python:
`permutation_importance`, `partial_dependence`, `ale`,
`context_influence`, `nearest_context`, `explain_prediction`,
`calibration_report`. R: `kogumo_importance`, `kogumo_pdp`,
`kogumo_ale`, `kogumo_context_influence`, `kogumo_nearest_context`,
`kogumo_explain`, `kogumo_calibration`.

Limits to state when you use them: importance is not causal, query
and context scope answer different questions and can disagree,
local explanations are occlusion contributions, not Shapley values,
and PDP extrapolates into feature combinations that may not exist.
Prefer ALE when features are correlated.

## Reporting checklist

- Split type and sizes; what was held out and never touched.
- Tier, `num_estimators`, context rows actually used, seed.
- Baseline numbers next to kogumo numbers, absolute units.
- Point metric, pinball, coverage and width at the stated level.
- Any escalation rung used, with its out-of-fold evidence; gate
  verdict if boosting was considered.
- If a diet was run: table counts for train, validation, and
  final held-out sets, dose, `best_step`, base vs diet pinball
  on untouched tables, and the kill-criteria verdict.
- Known limits: truncation at the context cap, calibration drift,
  extrapolation beyond the context range.
