# Classification API cheatsheet

Python and R expose the same classification surface for 2 to 10 labels.
Nano classification weights are published at
`Nanite-Labs/nanites-kogumo-nano-tabular-classification` (pinned
revision, `model.safetensors`) and download by default. Atto is in
training; `Nanite-Labs/nanites-kogumo-atto-tabular-classification`
is a placeholder name, so atto needs a local checkpoint or explicit
backend. The stub backend is for wiring and tests only. Nano
benchmark evidence is pilot only (3 datasets, 30 splits each).

## Core classifier

Python:

```python
from kogumo import KogumoClassifier, StubClassifierBackend

model = KogumoClassifier(
    tier="nano",                 # nano published, atto pending
    checkpoint=None,             # local override; nano downloads
    backend=None,                # StubClassifierBackend = wiring
    num_estimators=8,
    context_size=None,           # default cap 4096 context rows
    threshold=0.5,               # binary P(classes_[1])
    cost_matrix=None,            # K x K, overrides threshold/argmax
    class_weight=None,           # "balanced", "sqrt", or None
    balanced_context=False,
    random_state=0,
)
model.use(X_train, y_train)      # fit() is the same operation
proba = model.predict_proba(X_test)       # [n, K], classes_ order
labels = model.predict(X_test)
top_labels, top_proba = model.predict_topk(X_test, k=3)
```

R:

```r
library(kogumo)

model <- kogumo_classifier_use(
  X_train, y_train,
  tier = "nano",                 # nano published, atto pending
  weights_path = NULL,           # local override; nano downloads
  backend = NULL,                # kogumo_stub_backend() = wiring
  num_estimators = 8,
  context_size = NULL,           # default cap 4096 context rows
  threshold = 0.5,               # binary P(classes[2])
  cost_matrix = NULL,
  class_weight = NULL,
  balanced_context = FALSE,
  seed = 0)
proba <- predict(model, X_test, type = "prob")
labels <- predict(model, X_test, type = "class")
top <- kogumo_predict_topk(model, X_test, k = 3)
```

`kogumo_classifier_fit()` is the R alias. Python class codes are
0-based internally; R class codes are 1-based. Public labels are
preserved in both.

## Metrics and calibration

| task | Python | R |
|---|---|---|
| metrics | `classification_metrics()` | `kogumo_classification_metrics()` |
| log loss | `log_loss()` | `kogumo_log_loss()` |
| Brier | `brier_score()` | `kogumo_brier()` |
| reliability | `reliability_table()` | `kogumo_reliability()` |
| ECE | `expected_calibration_error()` | `kogumo_ece()` |
| OvR AUC | `auc_ovr()` | `kogumo_auc_ovr()` |
| fit calibrator | `fit_calibrator()` | `kogumo_fit_calibrator()` |
| apply calibrator | `ProbabilityCalibrator.predict_proba()` | `kogumo_calibrate_proba()` |
| calibrated wrapper | `CalibratedClassifier` | `kogumo_calibrate_classifier()` |
| reliability plot | `plot_classification_calibration()` | `kogumo_plot_classification_calibration()` |

Calibration methods are `auto`, `temperature`, `vector`, `dirichlet`,
`platt`, and `isotonic`. Platt and isotonic are binary one-vs-rest.
Auto selection uses cross-fitted log loss.

## Decisions and imbalance

| task | Python | R |
|---|---|---|
| threshold tuning | `threshold_tune()` | `kogumo_threshold_tune()` |
| decision curve | `decision_curve()` | `kogumo_decision_curve()` |
| expected-cost labels | `expected_cost_predict()` | `kogumo_expected_cost_predict()` |
| class weights | `class_weights()` | `kogumo_class_weights()` |
| prior correction | `prior_correction()` | `kogumo_prior_correction()` |
| balanced context | `balanced_context_indices()` | `kogumo_balanced_context()` |

Threshold criteria are `youden`, `f1`, and `cost`. Cost matrices use
`cost[truth, predicted]`.

## Wrappers

| task | Python | R |
|---|---|---|
| gated log-odds boosting | `LogOddsBoostingClassifier` | `kogumo_boost_classifier()` |
| Caruana ensemble | `CaruanaClassifier` | `kogumo_ensemble_classifier()` |
| conformal sets | `ConformalClassifier.predict_sets()` | `kogumo_conformal_classifier()`, `kogumo_predict_sets()` |
| conformal core | `conformal_scores()`, `conformal_quantile()`, `conformal_sets()` | `kogumo_conformal_scores()`, `kogumo_conformal_quantile()`, `kogumo_conformal_sets()` |
| binary tree booster | `HGBClassifier` | `kogumo_hgb_classifier()` |

Boosting design, stated plainly: binary is one logistic hgb.cpp
booster on base log-odds. Multiclass is one logistic booster per class,
one-vs-rest, renormalized by softmax. It is not a joint softmax
booster. The gate is cross-fitted OOF log loss.

Conformal methods are `aps` and `raps`. Sets are nonempty. Coverage is
marginal, not conditional.

## Training adapters

| task | Python | R |
|---|---|---|
| classifier architecture | `build_classifier()`, `NanoKumoClassifier` | `kogumo_classifier_model()` |
| fine-tune / distill | `finetune_classifier()` | `kogumo_finetune_classifier()` |
| stage-3 diet | `diet_classifier()` | `kogumo_diet_classifier()` |
| save weights | `save_checkpoint()` | `kogumo_save_weights()` |

Fine-tuning and diet training use cross-entropy, optional teacher
probabilities with temperature, mixed donor context for diet episodes,
and held-out or held-table log-loss selection. They require real
checkpoint weights for meaningful results; random-init runs are smoke
tests only.

## Explainability

| task | Python | R |
|---|---|---|
| permutation importance | `permutation_importance_classifier()` | `kogumo_importance_classifier()` |
| partial dependence | `partial_dependence_classifier()` | `kogumo_pdp_classifier()` |

Importance is held-out log-loss increase. PDP returns class
probabilities over a feature grid.
