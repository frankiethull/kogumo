# SPDX-License-Identifier: Apache-2.0
"""Classification helpers end to end on synthetic data.

Uses StubClassifierBackend so the example runs offline with no
download. Nano and atto classification weights are published; drop
the backend argument (``KogumoClassifier()``, or
``KogumoClassifier(tier="atto")``) to use them, every helper
below works unchanged. Stub numbers are wiring checks, not kogumo
performance.
"""
import numpy as np

from kogumo import (
    CalibratedClassifier, ConformalClassifier, KogumoClassifier,
    LogOddsBoostingClassifier, StubClassifierBackend,
    classification_metrics, threshold_tune,
)

rng = np.random.default_rng(0)
centers = rng.normal(scale=2.0, size=(3, 5))
y = rng.integers(0, 3, 1200)
X = centers[y] + rng.normal(size=(1200, 5))
y_test = rng.integers(0, 3, 400)
X_test = centers[y_test] + rng.normal(size=(400, 5))

base = KogumoClassifier(backend=StubClassifierBackend())
calibrated = CalibratedClassifier(base).fit(X, y)
print("calibrator:", calibrated.calibrator_.method)
print("OOF log loss raw -> calibrated:",
      round(calibrated.oof_metrics_["raw"]["log_loss"], 4), "->",
      round(calibrated.oof_metrics_["calibrated"]["log_loss"], 4))
print("test metrics:",
      {k: round(v, 4) if isinstance(v, float) else v
       for k, v in classification_metrics(
           y_test, calibrated.predict_proba(X_test)).items()})

boosted = LogOddsBoostingClassifier(
    KogumoClassifier(backend=StubClassifierBackend())).fit(X, y)
print("boost gate:", boosted.gate_)

conformal = ConformalClassifier(
    KogumoClassifier(backend=StubClassifierBackend()),
    alpha=0.1).fit(X, y)
sets = conformal.predict_sets(X_test)
print("conformal coverage:", round(
    float(sets[np.arange(len(y_test)), y_test].mean()), 3),
    "mean set size:", round(float(sets.sum(axis=1).mean()), 2))

# Binary threshold with stated costs: a missed positive costs 5x.
y_bin = (y == 0).astype(int)
binary = CalibratedClassifier(
    KogumoClassifier(backend=StubClassifierBackend())).fit(X, y_bin)
result = threshold_tune(y_bin, binary.predict_proba(X),
                        criterion="cost", cost_fp=1.0, cost_fn=5.0)
print("cost threshold:", round(result["threshold"], 3),
      "sensitivity:", round(result["sensitivity"], 3),
      "specificity:", round(result["specificity"], 3))
