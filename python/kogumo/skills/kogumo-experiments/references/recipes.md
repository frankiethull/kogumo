# Experiment loop recipes

Runnable skeletons. Replace the data split with the deployment
split for the table at hand (blocked for time, grouped for
entities), and keep the locked test untouched until the end.
Weights download once from Hugging Face and cache; pass a local
`checkpoint=` (Python) or `weights_path=` (R) to run offline.

## Python, regression loop

```python
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kogumo import (CaruanaEnsemble, ConformalRegressor,
                    KogumoRegressor, ResidualBoostingRegressor,
                    split_fingerprint, start_experiment_session)

# X, y, row_ids: numeric features, target, stable row ids.
# Temporal or grouped data: replace this shuffle with a blocked or
# grouped split that matches deployment.
idx = np.arange(len(y))
dev_idx, test_idx = train_test_split(idx, test_size=0.2,
                                     random_state=0)
train_idx, val_idx = train_test_split(dev_idx, test_size=0.25,
                                      random_state=0)
X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]

session = start_experiment_session(
    "experiments/run1", task="regression", metric="rmse",
    direction="lower", validation_ids=row_ids[val_idx],
    max_experiments=25,
    steering=["mode: user problem; accuracy first"])
# Every successful record must carry this fingerprint; the harness
# refuses a missing or mismatched one.
fp = split_fingerprint(row_ids[val_idx])


def rmse(pred):
    return float(np.sqrt(np.mean((np.asarray(pred) - y_val) ** 2)))


def timed(name, kind, make_pred, config):
    start = time.time()
    try:
        pred = make_pred()
    except Exception as exc:  # failures stay on the leaderboard
        session.record(name, kind=kind, status="failed",
                       note=f"{type(exc).__name__}: {exc}",
                       seconds=time.time() - start, config=config)
        raise
    session.record(name, kind=kind, score=rmse(pred),
                   seconds=time.time() - start, config=config,
                   fingerprint=fp)
    return pred


# Dumb baseline first, same validation rows as everything else.
# It is the reference, not a competitor.
timed("median-baseline", "baseline",
      lambda: np.full(len(y_val), np.median(y_train)),
      {"estimator": "median"})

# External lane, kind="external": ridge is a challenger, not a
# baseline. Same locked rows, preprocessing fit on train only,
# feature budget and tuning label recorded. See
# references/external.md for the full menu and licenses.
ridge = make_pipeline(StandardScaler(), Ridge())
timed("ridge-external", "external",
      lambda: ridge.fit(X_train, y_train).predict(X_val),
      {"estimator": "ridge", "features": "same as internal",
       "tuning": "default alpha, untuned"})
from sklearn.ensemble import HistGradientBoostingRegressor
hgb_ext = HistGradientBoostingRegressor(random_state=0)
timed("hgb-external", "external",
      lambda: hgb_ext.fit(X_train, y_train).predict(X_val),
      {"estimator": "HistGradientBoostingRegressor",
       "features": "same as internal",
       "tuning": "library defaults, untuned"})

# Foundation-model challenger pattern (TabICLv2 shown; TabPFN and
# Kumo Tabular Small follow the same shape). Import guard plus a
# recorded skip: never install or download weights without user
# approval. Verified import and constructor only; check the
# installed version's docs and weight license before running.
try:
    from tabicl import TabICLRegressor
except ImportError:
    session.record(
        "tabicl-external", kind="external", status="failed",
        note="skipped: tabicl not installed, install not approved",
        config={"estimator": "TabICLRegressor",
                "weights": "BSD-3-Clause checkpoints, "
                           "download on first use"})
else:
    tabicl = TabICLRegressor()
    timed("tabicl-external", "external",
          lambda: tabicl.fit(X_train, y_train).predict(X_val),
          {"estimator": "TabICLRegressor",
           "features": "same as internal",
           "tuning": "pretrained, untuned",
           "weights": "TabICLv2 default checkpoint, BSD-3-Clause"})

# Tier sweep, smallest first, equal estimators and seed.
for tier in ("zepto", "atto", "nano", "micro"):
    model = KogumoRegressor(tier=tier, num_estimators=8,
                            random_state=0)
    timed(tier, "tier",
          lambda m=model: m.use(X_train, y_train).predict(X_val),
          {"tier": tier, "num_estimators": 8, "seed": 0})

# Self vs hgb gated boosting on the current best tier. The gate
# decides; record its verdict either way.
for label, residual in (("self", None), ("hgb", "hgb")):
    boosted = ResidualBoostingRegressor(
        estimator=KogumoRegressor(tier="atto", num_estimators=8,
                                  random_state=0),
        residual_estimator=residual, cv=5)
    start = time.time()
    boosted.use(X_train, y_train)
    session.record(
        f"atto-boost-{label}", kind="boost",
        score=rmse(boosted.predict(X_val)),
        seconds=time.time() - start,
        config={"tier": "atto", "residual": label,
                "gate": bool(boosted.gate_.boost),
                "shrinkage": float(boosted.shrinkage_)},
        fingerprint=fp)

# Ensemble: tiers plus boosted member plus ridge, Caruana on OOF.
# Budget warning: a boosted member inside Caruana multiplies cost
# (ensemble folds x boost folds x estimators); measured about
# 16 minutes for this node alone on a contended CPU at n_train=900,
# and the weights can still collapse to one member. On a tight
# budget, drop the boosted member first and keep the tiers.
ensemble = CaruanaEnsemble(
    [("atto", KogumoRegressor(tier="atto", num_estimators=8,
                              random_state=0)),
     ("zepto", KogumoRegressor(tier="zepto", num_estimators=8,
                               random_state=0)),
     ("atto-hgb", ResidualBoostingRegressor(
         estimator=KogumoRegressor(tier="atto", num_estimators=8,
                                   random_state=0),
         residual_estimator="hgb", cv=5)),
     ("ridge", make_pipeline(StandardScaler(), Ridge()))],
    cv=5)  # blocked splitter for temporal data
start = time.time()
ensemble.use(X_train, y_train)
session.record(
    "ensemble", kind="ensemble",
    score=rmse(ensemble.predict(X_val)),
    seconds=time.time() - start,
    config={"weights": {k: float(v)
                        for k, v in ensemble.weights_.items()}},
    fingerprint=fp)

# Conformal intervals on the winning setup, calibration held out
# inside the wrapper, coverage and width on validation. The
# wrapper shuffles its calibration split: for temporal or grouped
# data use conformal_cqr() on an explicit calibration block
# instead.
conformal = ConformalRegressor(
    estimator=KogumoRegressor(tier="atto", num_estimators=8,
                              random_state=0),
    alpha=0.2, method="cqr", random_state=0).use(X_train, y_train)
lo, hi = conformal.predict_interval(X_val)
session.record(
    "atto-conformal80", kind="conformal",
    score=rmse(conformal.predict(X_val)),
    metrics={"coverage80": float(np.mean((y_val >= lo)
                                         & (y_val <= hi))),
             "width80": float(np.mean(hi - lo))},
    config={"alpha": 0.2, "method": "cqr"}, fingerprint=fp)

facts = session.write_report()
print(session.leaderboard())
print("best internal:", facts["best_internal"]["name"],
      "best external:",
      facts["best_external"]["name"]
      if facts["best_external"] else None,
      "improvement vs baseline:",
      facts["improvement_vs_baseline"])
# Only now: score the winning setup once on the locked test rows.
```

The functional forms work on a session directory directly:
`record_experiment()`, `best_experiment()`,
`experiment_leaderboard()`, `write_experiment_report()`, and
`add_steering()` in Python; `kogumo_record_experiment()`,
`kogumo_best_experiment()`, `kogumo_experiment_leaderboard()`,
`kogumo_experiment_report()`, and `kogumo_add_steering()` in R.

Feature ideas slot in as their own `timed(...)` calls with
`kind="features"`, transforming X inside the training fold only
and applying the fitted transform to validation.

## Python, classification loop

```python
from kogumo import (CalibratedClassifier, CaruanaClassifier,
                    ConformalClassifier, KogumoClassifier,
                    LogOddsBoostingClassifier, classification_metrics,
                    log_loss, split_fingerprint,
                    start_experiment_session)

# y_train / y_val are 0-based integer codes here (encode string or
# 1-based labels first, e.g. with encode_labels); the prior and the
# conformal coverage indexing below assume that encoding.
session = start_experiment_session(
    "experiments/cls1", task="classification", metric="log_loss",
    direction="lower", validation_ids=row_ids[val_idx],
    max_experiments=25)
fp = split_fingerprint(row_ids[val_idx])

prior = np.bincount(y_train, minlength=len(np.unique(y_train)))
prior = prior / prior.sum()
session.record("prior-baseline", kind="baseline",
               score=log_loss(y_val, np.tile(prior, (len(y_val), 1))),
               fingerprint=fp)

# External lane: logistic regression is a challenger, not a
# baseline. Same rows, scaler fit on train only.
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
logit = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=1000))
logit.fit(X_train, y_train)
session.record(
    "logistic-external", kind="external",
    score=log_loss(y_val, logit.predict_proba(X_val)),
    config={"estimator": "LogisticRegression",
            "features": "same as internal",
            "tuning": "default C, untuned"}, fingerprint=fp)

nano = KogumoClassifier(tier="nano", num_estimators=8,
                        random_state=0)  # published weights
proba = nano.use(X_train, y_train).predict_proba(X_val)
metrics = {k: v for k, v in
           classification_metrics(y_val, proba).items()
           if v == v}  # drop NaN (class absent from validation)
session.record("nano", kind="tier", score=log_loss(y_val, proba),
               metrics=metrics,
               config={"tier": "nano", "seed": 0}, fingerprint=fp)

for label in ("self", "hgb"):
    boosted = LogOddsBoostingClassifier(
        estimator=KogumoClassifier(tier="nano", num_estimators=8,
                                   random_state=0),
        residual=label, cv=5).use(X_train, y_train)
    session.record(f"nano-boost-{label}", kind="boost",
                   score=log_loss(
                       y_val, boosted.predict_proba(X_val)),
                   config={"residual": label,
                           "gate": boosted.gate_}, fingerprint=fp)

ensemble = CaruanaClassifier(
    [("nano", KogumoClassifier(tier="nano", num_estimators=8,
                               random_state=0)),
     ("nano-hgb", LogOddsBoostingClassifier(
         estimator=KogumoClassifier(tier="nano", num_estimators=8,
                                    random_state=0),
         residual="hgb", cv=5))],
    cv=5, metric="logloss").use(X_train, y_train)
session.record("ensemble", kind="ensemble",
               score=log_loss(y_val,
                              ensemble.predict_proba(X_val)),
               config={"weights": ensemble.weights_},
               fingerprint=fp)

calibrated = CalibratedClassifier(
    estimator=KogumoClassifier(tier="nano", num_estimators=8,
                               random_state=0),
    method="auto", cv=5).use(X_train, y_train)
session.record("nano-calibrated", kind="conformal",
               score=log_loss(
                   y_val, calibrated.predict_proba(X_val)),
               config={"calibration": "auto"}, fingerprint=fp)

sets = ConformalClassifier(
    estimator=KogumoClassifier(tier="nano", num_estimators=8,
                               random_state=0),
    alpha=0.1, method="raps", cv=5).use(X_train, y_train)
membership = sets.predict_sets(X_val)
session.record(
    "nano-sets90", kind="conformal",
    score=log_loss(y_val, sets.predict_proba(X_val)),
    metrics={"coverage90": float(np.mean(
                 membership[np.arange(len(y_val)), y_val])),
             "mean_set_size": float(membership.sum(axis=1).mean())},
    config={"alpha": 0.1, "method": "raps"}, fingerprint=fp)

facts = session.write_report()
print(session.leaderboard())
```

Thresholds and costs come after calibration, on calibrated
probabilities: `threshold_tune()`, `expected_cost_predict()`.

## R, regression loop

```r
library(kogumo)

session <- kogumo_experiment_session(
  "experiments/run1", task = "regression", metric = "rmse",
  direction = "lower", validation_ids = val_ids,
  max_experiments = 25,
  steering = "mode: user problem; accuracy first")
# Every successful record must carry this fingerprint; the harness
# refuses a missing or mismatched one.
fp <- kogumo_split_fingerprint(val_ids)

rmse <- function(pred) sqrt(mean((pred - y_val)^2))

kogumo_record_experiment(
  session, "median-baseline", kind = "baseline",
  score = rmse(rep(median(y_train), length(y_val))),
  fingerprint = fp)

fits <- list()
for (tier in c("zepto", "atto", "nano", "micro")) {
  start <- proc.time()[["elapsed"]]
  fit <- kogumo_use(x_train, y_train, tier = tier,
                    num_estimators = 8, seed = 0)
  fits[[tier]] <- fit
  kogumo_record_experiment(
    session, tier, kind = "tier",
    score = rmse(predict(fit, new_data = x_val, type = "median")),
    seconds = proc.time()[["elapsed"]] - start,
    config = list(tier = tier, num_estimators = 8, seed = 0),
    fingerprint = fp)
}

for (residual in c("self", "hgb")) {
  boosted <- kogumo_boost(fits$atto, folds = 5,
                          residual = residual)
  kogumo_record_experiment(
    session, paste0("atto-boost-", residual), kind = "boost",
    score = rmse(predict(boosted, new_data = x_val,
                         type = "median")),
    config = list(tier = "atto", residual = residual,
                  active = boosted$active,
                  shrinkage = boosted$shrinkage),
    fingerprint = fp)
}

ensemble <- kogumo_ensemble(fits[c("atto", "zepto", "micro")],
                            folds = 5)  # blocked = TRUE if temporal
kogumo_record_experiment(
  session, "ensemble", kind = "ensemble",
  score = rmse(predict(ensemble, new_data = x_val,
                       type = "median")),
  config = list(weights = kogumo_weights(ensemble)$weight),
  fingerprint = fp)

conformal <- kogumo_conformal(fits$atto, alpha = 0.2,
                              method = "cqr", seed = 0)
interval <- predict(conformal, new_data = x_val, type = "interval")
kogumo_record_experiment(
  session, "atto-conformal80", kind = "conformal",
  score = rmse(predict(fits$atto, new_data = x_val,
                       type = "median")),
  metrics = list(
    coverage80 = mean(y_val >= interval$.pred_lower &
                      y_val <= interval$.pred_upper),
    width80 = mean(interval$.pred_upper -
                   interval$.pred_lower)),
  config = list(alpha = 0.2, method = "cqr"), fingerprint = fp)

# External lane in R: glmnet ridge/logistic and ranger are
# challengers (kind = "external"), never baseline rows. Guard on
# availability and record the skip; never install without user
# approval. Pattern only: adapt the fit/predict calls to the
# installed package version.
if (requireNamespace("glmnet", quietly = TRUE)) {
  ridge_fit <- glmnet::glmnet(x_train, y_train, alpha = 0)
  pred <- as.numeric(predict(ridge_fit, newx = x_val,
                             s = 0.01))
  kogumo_record_experiment(
    session, "ridge-external", kind = "external",
    score = rmse(pred),
    config = list(estimator = "glmnet ridge",
                  features = "same as internal",
                  tuning = "fixed lambda, untuned"),
    fingerprint = fp)
} else {
  kogumo_record_experiment(
    session, "ridge-external", kind = "external",
    status = "failed",
    note = "skipped: glmnet not installed, install not approved",
    config = list(estimator = "glmnet ridge"))
}

facts <- kogumo_experiment_report(session)
cat(kogumo_experiment_leaderboard(session))
facts$best_internal$name
facts$best_external$name
```

R classification mirrors the Python loop with
`kogumo_classifier_use()`, `kogumo_log_loss()`,
`kogumo_boost_classifier()`, `kogumo_ensemble_classifier()`,
`kogumo_calibrate_classifier()`, `kogumo_conformal_classifier()`,
and `kogumo_predict_sets()`. Class codes are 1-based in R,
0-based in Python; quantile columns likewise. State which point
prediction a regression score used: Python `predict()` is the
median, R `predict(type = "numeric")` is the mean over quantiles,
`type = "median"` matches Python.
