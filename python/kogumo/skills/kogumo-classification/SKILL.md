---
name: kogumo-classification
description: Use kogumo classification helpers for tabular binary or multiclass problems with 2 to 10 labels in Python or R, especially calibrated probabilities, prediction sets, cost-sensitive decisions, imbalanced classes, gated log-odds boosting, ensembling, fine-tuning, distillation, or stage-3 diet training. Nano and atto classification weights are published and download by default; never report stub backend numbers or the 3-dataset pilots as full benchmark performance.
---

# Solving classification problems with kogumo

Kogumo classification is the shrunk Kumo Tabular Small design with a
10-class head. It supports 2 to 10 labels; binary is the K = 2 special
case, not a separate API. Nano and atto are the classification tiers.
Both are published and download by default in both languages
(`tier="atto"` / `tier = "atto"` for the smaller checkpoint). A
local checkpoint (`checkpoint=` in Python, `weights_path=` in R) or
an explicit probability backend overrides the download. It never
falls back to regression weights.

`StubClassifierBackend` in Python and `kogumo_stub_backend()` in R are
deterministic centroid stand-ins for wiring, examples, and tests. Their
numbers are not kogumo performance and must be labeled that way.

Checkpoint repos are separate from regression. Nano and atto are
live at `Nanite-Labs/nanites-kogumo-nano-tabular-classification`
and `Nanite-Labs/nanites-kogumo-atto-tabular-classification`
(pinned revisions, `model.safetensors`, 10-class head, default
download, cached separately from regression weights). Nano and
atto benchmark evidence is pilot only: 3 TabArena classification
datasets, 30 splits each, per tier, model cards (atto pilot:
context 4096, 4 estimators, anneal log loss 0.0283, MIC 0.4543,
blood-transfusion AUC about 0.746, 89/90 paired splits vs RF
defaults). Full 38-dataset TabArena classification is pending;
never present either pilot as a full benchmark result.

Read `references/api.md` for the Python and R cheatsheet and
`references/pitfalls.md` before reporting results.

## Workflow

### 1. Inspect labels, leakage, and structure

- Confirm 2 to 10 distinct labels. More than 10 is outside the head;
  do not silently merge labels or threshold a regression median.
- Check class counts and the deployment class prior. Accuracy is a trap
  under imbalance; lead with log loss and per-class results.
- Remove leakage features and identifiers. Encode categorical features
  numerically inside the training fold only.
- Decide the split from deployment structure: random for iid rows,
  blocked for time, grouped for repeated entities or sites. Keep a final
  held-out set untouched by calibration, threshold, and model choices.

### 2. Fit context, predict probabilities

`use()` and `fit()` store labeled context; no parameters train in
normal use. Probabilities are `[n, K]` in `classes_` order in Python
and `classes` order in R.

Python, published nano weights by default (`tier="atto"` for atto):

```python
from kogumo import KogumoClassifier

model = KogumoClassifier(tier="nano")  # downloads once, cached
model.use(X_train, y_train)
proba = model.predict_proba(X_test)
labels = model.predict(X_test)
top_labels, top_proba = model.predict_topk(X_test, k=3)
```

R, published nano weights by default:

```r
library(kogumo)

model <- kogumo_classifier_use(X_train, y_train, tier = "nano")
proba <- predict(model, X_test, type = "prob")
labels <- predict(model, X_test, type = "class")
top <- kogumo_predict_topk(model, X_test, k = 3)
```

For wiring only, replace the checkpoint argument with
`backend=StubClassifierBackend()` in Python or
`backend = kogumo_stub_backend()` in R.

Context is capped at 4096 rows by default and keeps the most recent
rows unless `balanced_context` is enabled. State any truncation. Every
class must remain represented in context.

### 3. Evaluate probability quality first

Report held-out log loss as the selection metric, plus Brier score,
ECE with a reliability table, macro or per-class results, and OvR AUC
only as a ranking measure. AUC does not prove probabilities are usable
for thresholds or expected costs.

Python: `classification_metrics(y, proba)`,
`classification_calibration_report(y, proba)`.
R: `kogumo_classification_metrics(y, proba)`,
`kogumo_reliability(y, proba)`.

Run a dumb baseline, such as the training class prior, and a simple
logistic or tree baseline where appropriate. Report absolute metric
deltas, seed spread for small differences, and the split design.

### 4. Calibrate before thresholds or costs

Calibration is fit on out-of-fold probabilities. The wrapper reports raw
and calibrated OOF metrics; calibrated OOF metrics use per-fold
calibrators, so they are not scored on their own fit rows.

Methods: temperature, vector, and Dirichlet scaling for multiclass;
Platt and isotonic one-vs-rest for binary; `method="auto"` selects by
cross-fitted log loss. Prefer temperature on small data. Vector and
Dirichlet need enough rows per class to justify their parameters.

Python: `CalibratedClassifier(base).fit(X, y)`.
R: `kogumo_calibrate_classifier(model, X, y)`.

Calibrate after class weighting or prior correction, not before. A
threshold tuned on uncalibrated probabilities is not portable.

### 5. Decide with stated costs

Binary: tune `threshold` with Youden, F1, or explicit false-positive
and false-negative costs, then use a decision curve when the operating
range matters. Multiclass: pass a K x K `cost_matrix`, where entry
`[i, j]` is the cost of predicting class j when truth is i; prediction
is argmin expected cost. Do not present 0.5 or argmax as principled
when costs are asymmetric.

Python: `threshold_tune()`, `decision_curve()`,
`expected_cost_predict()`.
R: `kogumo_threshold_tune()`, `kogumo_decision_curve()`,
`kogumo_expected_cost_predict()`.

### 6. Escalate only with out-of-fold evidence

1. **Ensemble.** Caruana greedy selection on OOF probabilities, scored
   by log loss or OvR AUC. Python `CaruanaClassifier`; R
   `kogumo_ensemble_classifier()`.
2. **Gated log-odds boosting.** Binary uses one logistic hgb.cpp
   booster with the base log-odds as offset. Multiclass uses one
   logistic booster per class, one-vs-rest, then softmax
   renormalization. It is not a joint softmax booster. Correctors are
   cross-fitted and the gate scores cross-fitted corrections by OOF
   log loss; if no shrinkage beats the base, prediction is base alone.
   `residual="self"` in Python or `residual = "self"` in R uses kogumo
   context refits instead of trees. One gated round is the design; do
   not iterate past a closed gate.
3. **Conformal sets.** APS or RAPS prediction sets at `1 - alpha`.
   Coverage is marginal under exchangeability, not conditional on
   class, site, or regime. Report coverage and mean set size together,
   plus per-class coverage for rare classes.
4. **Fine-tune or distill.** Cross-entropy training with held-out
   log-loss selection and best-state restore. Teacher distillation
   matches temperature-softened teacher probabilities. Compare against
   the frozen checkpoint on untouched data and check calibration after.
5. **Stage-3 diet.** Only for many related tables sharing a schema and
   deployment on new tables from that family. Mixed donor context,
   whole-table validation, held-table log-loss selection, and soup
   averaging mirror the regression diet. One table means fine-tune,
   not diet.

### 7. Explain with limits

Permutation importance is measured as held-out log-loss increase.
Partial dependence shows class probability over a feature grid.
Reliability plots show calibration by bin and class. Importance is not
causal, PDP can extrapolate into feature combinations that do not
exist, and neither proves a decision rule is fair or safe.

Python: `permutation_importance_classifier()`,
`partial_dependence_classifier()`,
`plot_classification_calibration()`.
R: `kogumo_importance_classifier()`, `kogumo_pdp_classifier()`,
`kogumo_plot_classification_calibration()`.

## Reporting checklist

- Label count, class counts, split design, and untouched test size.
- Checkpoint tier and source, or explicit stub/backend labeling.
- Context rows used, truncation, estimator count, and seed.
- Log loss, Brier, ECE/reliability, per-class results, and baseline.
- Calibration method and raw vs calibrated OOF log loss.
- Threshold or cost matrix actually used, with its rationale.
- Boosting gate verdict and shrinkage, ensemble weights, or conformal
  coverage plus set size when those rungs are used.
- What was not verified. Nano and atto classification evidence is
  a 3-dataset pilot per tier, not full TabArena.
