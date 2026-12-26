# SPDX-License-Identifier: Apache-2.0
"""Extensions worked example: readable wrappers first, low-level core
after, on the diabetes dataset.

Install from the repository (see python/README.md), then run this
file. Weights download from Hugging Face on first use and cache
locally, as in examples/quickstart.py. To use a local checkpoint
instead, set the KOGUMO_CHECKPOINT environment variable to its path.

The three wrappers (ConformalRegressor, CaruanaEnsemble,
ResidualBoostingRegressor) do the honest bookkeeping themselves: a
held-out calibration split for conformal intervals, and out-of-fold
(OOF) predictions for ensemble selection and the boosting gate.
Diabetes is an iid table, so shuffled folds are fine here. For
temporal data pass a blocked cv splitter instead (for example
TimeSeriesSplit); shuffled or stratified folds leak regime neighbors
across the fold boundary and every diagnostic would chase the leak.
The functional core (conformal_cqr, caruana, boost_gate, and
friends) is shown at the end for when you already have OOF
predictions or quantile matrices of your own.

Data is kept small and num_estimators low so this runs on CPU in a
couple of minutes. Raise both for real work.
"""
import os

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kogumo import (CaruanaEnsemble, ConformalRegressor, KogumoRegressor,
                    ResidualBoostingRegressor, boost_gate, boost_shrinkage,
                    caruana, conformal_cqr, conformal_mondrian)

CHECKPOINT = os.environ.get("KOGUMO_CHECKPOINT") or None


def make_kogumo(context_size=None):
    return KogumoRegressor(
        tier="zepto", num_estimators=4, context_size=context_size,
        random_state=0, checkpoint=CHECKPOINT,
    )


def rmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def coverage_width(lower, upper, y):
    coverage = float(np.mean((y >= lower) & (y <= upper)))
    width = float(np.mean(upper - lower))
    return coverage, width


data = load_diabetes(as_frame=True).frame
X = data.drop(columns="target")
y = data["target"].to_numpy()
# Subsample for speed: 300 dev rows, 120 held-out test rows.
X_dev, X_test, y_dev, y_test = train_test_split(
    X.iloc[:420], y[:420], test_size=120, random_state=0
)
X_dev = X_dev.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
print(f"dev {len(y_dev)} rows, test {len(y_test)} rows, "
      f"checkpoint {'local file' if CHECKPOINT else 'Hugging Face zepto'}")

# -- conformal intervals --------------------------------------------------
# ConformalRegressor holds out 25% of the dev rows for calibration;
# the base model only ever sees the other 75% as context. CQR gives
# one correction for all rows, Mondrian one per predicted-median
# quintile. Same seed, so both use the same split and context.
conformal = ConformalRegressor(
    estimator=make_kogumo(), alpha=0.2, calibration_size=0.25,
    random_state=0,
)
conformal.use(X_dev, y_dev)
lower, upper = conformal.predict_interval(X_test)
cqr_cov, cqr_width = coverage_width(lower, upper, y_test)
raw_q = conformal.estimator_.predict_quantiles(X_test)
raw_cov, raw_width = coverage_width(raw_q[:, 9], raw_q[:, 89], y_test)

mondrian = ConformalRegressor(
    estimator=make_kogumo(), alpha=0.2, method="mondrian",
    calibration_size=0.25, n_groups=5, random_state=0,
)
mondrian.use(X_dev, y_dev)
mond_lower, mond_upper = mondrian.predict_interval(X_test)
mond_cov, mond_width = coverage_width(mond_lower, mond_upper, y_test)

print(f"\nconformal test RMSE (median) "
      f"{rmse(conformal.predict(X_test), y_test):.2f} "
      f"(target std {y_test.std():.2f})")
print(f"P10-P90 interval on test (nominal coverage 0.80):")
print(f"  raw       coverage {raw_cov:.3f}, mean width {raw_width:.1f}")
print(f"  CQR       coverage {cqr_cov:.3f}, mean width {cqr_width:.1f} "
      f"(correction {conformal.correction_:.1f}, "
      f"raw calibration coverage {conformal.raw_cal_coverage_:.3f})")
print(f"  Mondrian  coverage {mond_cov:.3f}, mean width {mond_width:.1f} "
      f"(per-quintile corrections "
      f"{np.round(mondrian.corrections_, 1).tolist()})")

# -- Caruana ensemble selection -------------------------------------------
# Candidates can be any sklearn regressors: kogumo tiers or context
# variants, pipelines, trees. Selection runs on honest OOF
# predictions (3 shuffled folds, fine for this iid table), then every
# candidate is refitted on all dev rows.
ensemble = CaruanaEnsemble(
    [
        ("kogumo", make_kogumo()),
        ("kogumo_ctx64", make_kogumo(context_size=64)),
        ("ridge", make_pipeline(StandardScaler(), Ridge())),
        ("extra_trees", ExtraTreesRegressor(n_estimators=200,
                                            random_state=0)),
    ],
    cv=KFold(n_splits=3, shuffle=True, random_state=0),
)
ensemble.use(X_dev, y_dev)
print(f"\nCaruana picks: {ensemble.picks_}")
print(f"Caruana weights: "
      f"{ {k: round(v, 3) for k, v in ensemble.weights_.items() if v > 0} }")
print(f"Caruana OOF RMSE {ensemble.oof_rmse_:.2f} "
      f"(singles: "
      f"{ {k: round(v, 2) for k, v in ensemble.single_rmse_.items()} })")
print(f"Caruana test RMSE {rmse(ensemble.predict(X_test), y_test):.2f}")

# -- gated residual boosting ----------------------------------------------
# Default residual estimator is a clone of the base, so this boosts
# kogumo with kogumo. The gate decides from the OOF residual
# correlation; if it refuses, predict() is the base model alone and
# gate_ says why.
boosted = ResidualBoostingRegressor(
    estimator=make_kogumo(),
    cv=KFold(n_splits=3, shuffle=True, random_state=0),
)
boosted.use(X_dev, y_dev)
print(f"\nboost gate: boost={boosted.gate_.boost}, "
      f"resid_corr={boosted.resid_corr_:.3f} ({boosted.gate_.reason})")
print(f"boost shrinkage: {boosted.shrinkage_:.2f}, OOF RMSE "
      f"{boosted.base_oof_rmse_:.2f} -> {boosted.oof_rmse_:.2f}")
print(f"boosted test RMSE {rmse(boosted.predict(X_test), y_test):.2f}")

# Opt-in tree corrector: vendored hgb.cpp behind the same gate.
boosted_hgb = ResidualBoostingRegressor(
    estimator=make_kogumo(),
    residual_estimator="hgb",
    cv=KFold(n_splits=3, shuffle=True, random_state=0))
boosted_hgb.use(X_dev, y_dev)
print(f"hgb boost gate: boost={boosted_hgb.gate_.boost}, "
      f"resid_corr={boosted_hgb.resid_corr_:.3f}, "
      f"shrinkage={boosted_hgb.shrinkage_:.2f}")
print(f"hgb boosted test RMSE "
      f"{rmse(boosted_hgb.predict(X_test), y_test):.2f}")

# -- low-level functional core --------------------------------------------
# The wrappers above are built on these functions. Use them directly
# when you already have honest OOF predictions or quantile matrices,
# for example from blocked folds on temporal data. Small synthetic
# arrays here, just to show the shapes.
rng = np.random.default_rng(0)
median_cal = rng.normal(size=200)
y_cal = median_cal + rng.normal(scale=1.5, size=200)
offsets = (np.arange(1, 100) / 100.0 - 0.5) * 2.0
q_cal = median_cal[:, None] + offsets[None, :]
median_test = rng.normal(size=50)
q_test = median_test[:, None] + offsets[None, :]

cal = conformal_cqr(q_cal, y_cal, q_test, alpha=0.2)
cal_g = conformal_mondrian(q_cal, y_cal, q_test,
                           group_cal=median_cal, group_test=median_test,
                           alpha=0.2, n_groups=5)
print(f"\nlow-level conformal_cqr correction {cal.correction:.2f}, "
      f"raw calibration coverage {cal.raw_cal_coverage:.3f}")
print(f"low-level conformal_mondrian corrections "
      f"{np.round(cal_g.corrections, 2).tolist()}")

oof = pd.DataFrame({
    "noisy": y_cal + rng.normal(scale=0.5, size=200),
    "noisier": y_cal + rng.normal(scale=1.0, size=200),
    "shifted": y_cal + 1.0,
})
sel = caruana(oof, y_cal)
print(f"low-level caruana weights "
      f"{ {k: round(v, 3) for k, v in sel.weights.items()} }, "
      f"OOF RMSE {sel.oof_rmse:.2f}")

base_oof = median_cal
resid_oof = 0.8 * (y_cal - base_oof) + rng.normal(scale=0.5, size=200)
gate = boost_gate(base_oof, resid_oof, y_cal)
shrink = boost_shrinkage(base_oof, resid_oof, y_cal)
print(f"low-level boost_gate boost={gate.boost}, "
      f"resid_corr={gate.resid_corr:.3f}; "
      f"boost_shrinkage lr={shrink.lr:.2f}")
