# SPDX-License-Identifier: Apache-2.0
"""Extensions worked example: gated boosting, Caruana ensembling, and
conformal calibration on the diabetes dataset.

Install from the repository (see python/README.md), then run this
file. Weights download from Hugging Face on first use and cache
locally, as in examples/quickstart.py. To use a local checkpoint
instead, set the KOGUMO_CHECKPOINT environment variable to its path.

Everything below runs on honest out-of-fold (OOF) predictions: the
dev rows are split into 3 folds, and each fold is predicted by a
model whose context contains only the other folds. Diabetes is an
iid table, so shuffled folds are fine here. For temporal data use
blocked folds instead; shuffled or stratified folds leak regime
neighbors across the fold boundary and every diagnostic below would
chase the leak.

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

from kogumo import (KogumoRegressor, boost_gate, boost_shrinkage, caruana,
                    conformal_cqr, conformal_mondrian)

CHECKPOINT = os.environ.get("KOGUMO_CHECKPOINT") or None


def make_kogumo(context_size=None):
    return KogumoRegressor(
        tier="zepto", num_estimators=2, context_size=context_size,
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
# Subsample for speed: 240 dev rows for OOF work, 120 held-out test rows.
X_dev, X_test, y_dev, y_test = train_test_split(
    X.iloc[:360], y[:360], test_size=120, random_state=0
)
X_dev = X_dev.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
print(f"dev {len(y_dev)} rows, test {len(y_test)} rows, "
      f"checkpoint {'local file' if CHECKPOINT else 'Hugging Face zepto'}")

# -- honest OOF predictions ---------------------------------------------
# Two kogumo context variants plus two sklearn candidates. q_oof keeps
# the full 99 quantiles from the full-context variant for conformal
# calibration later.
folds = list(KFold(n_splits=3, shuffle=True, random_state=0).split(X_dev))
q_oof = np.zeros((len(y_dev), 99))
oof = pd.DataFrame(index=range(len(y_dev)),
                   columns=["kogumo_full", "kogumo_ctx64", "ridge", "extra_trees"],
                   dtype=float)
kogumo_full = make_kogumo()
kogumo_ctx64 = make_kogumo(context_size=64)
for train_idx, val_idx in folds:
    kogumo_full.use(X_dev.iloc[train_idx], y_dev[train_idx])
    q_oof[val_idx] = kogumo_full.predict_quantiles(X_dev.iloc[val_idx])
    oof.loc[val_idx, "kogumo_full"] = np.median(q_oof[val_idx], axis=1)

    kogumo_ctx64.use(X_dev.iloc[train_idx], y_dev[train_idx])
    oof.loc[val_idx, "kogumo_ctx64"] = kogumo_ctx64.predict(X_dev.iloc[val_idx])

    ridge = make_pipeline(StandardScaler(), Ridge())
    ridge.fit(X_dev.iloc[train_idx], y_dev[train_idx])
    oof.loc[val_idx, "ridge"] = ridge.predict(X_dev.iloc[val_idx])

    trees = ExtraTreesRegressor(n_estimators=200, random_state=0)
    trees.fit(X_dev.iloc[train_idx], y_dev[train_idx])
    oof.loc[val_idx, "extra_trees"] = trees.predict(X_dev.iloc[val_idx])

print("\nsingle-candidate OOF RMSE:")
for name in oof.columns:
    print(f"  {name:14s} {rmse(oof[name].to_numpy(), y_dev):.2f}")

# -- Caruana ensemble selection ------------------------------------------
ensemble = caruana(oof, y_dev)
print(f"\nCaruana picks: {ensemble.picks}")
print(f"Caruana weights: "
      f"{ {k: round(v, 3) for k, v in ensemble.weights.items() if v > 0} }")
print(f"Caruana OOF RMSE {ensemble.oof_rmse:.2f} "
      f"(best single {min(ensemble.single_rmse.values()):.2f})")

# -- gated residual boosting ---------------------------------------------
# Second pass: predict the base model's residuals. The residual target
# for each training row is its honest OOF residual, and each fold's
# residual model never sees that fold, so resid_oof is honest too.
# Never train a residual model on in-context residuals; those leak.
base_oof = oof["kogumo_full"].to_numpy()
resid_target = y_dev - base_oof
resid_oof = np.zeros(len(y_dev))
for train_idx, val_idx in folds:
    kogumo_full.use(X_dev.iloc[train_idx], resid_target[train_idx])
    resid_oof[val_idx] = kogumo_full.predict(X_dev.iloc[val_idx])

gate = boost_gate(base_oof, resid_oof, y_dev)
shrinkage = boost_shrinkage(base_oof, resid_oof, y_dev)
print(f"\nboost gate: boost={gate.boost}, resid_corr={gate.resid_corr:.3f} "
      f"({gate.reason})")
print(f"boost shrinkage: lr={shrinkage.lr:.2f}, OOF RMSE "
      f"{shrinkage.base_rmse:.2f} -> {shrinkage.oof_rmse:.2f}")
boosted = gate.boost and shrinkage.lr > 0

# -- test predictions -----------------------------------------------------
kogumo_full.use(X_dev, y_dev)
q_test = kogumo_full.predict_quantiles(X_test)
test_pred = {"kogumo_full": np.median(q_test, axis=1)}
if ensemble.weights["kogumo_ctx64"] > 0:
    kogumo_ctx64.use(X_dev, y_dev)
    test_pred["kogumo_ctx64"] = kogumo_ctx64.predict(X_test)
ridge = make_pipeline(StandardScaler(), Ridge()).fit(X_dev, y_dev)
test_pred["ridge"] = ridge.predict(X_test)
trees = ExtraTreesRegressor(n_estimators=200, random_state=0).fit(X_dev, y_dev)
test_pred["extra_trees"] = trees.predict(X_test)

ensemble_test = sum(
    ensemble.weights[name] * test_pred[name]
    for name in oof.columns if ensemble.weights[name] > 0
)
print(f"\ntest RMSE kogumo_full {rmse(test_pred['kogumo_full'], y_test):.2f}, "
      f"Caruana ensemble {rmse(ensemble_test, y_test):.2f} "
      f"(target std {y_test.std():.2f})")

if boosted:
    kogumo_full.use(X_dev, resid_target)
    boosted_test = (test_pred["kogumo_full"]
                    + shrinkage.lr * kogumo_full.predict(X_test))
    print(f"test RMSE boosted kogumo_full {rmse(boosted_test, y_test):.2f}")
else:
    print("boosting refused or lr = 0; no boosted test prediction")

# -- conformal calibration ------------------------------------------------
# Calibrate on the honest OOF quantiles, apply to the test quantiles.
# Note the test model saw all dev rows as context while calibration
# rows were predicted from 2/3 of dev, so calibration is slightly
# conservative. CQR fixes aggregate coverage; Mondrian gives each
# predicted-median quintile its own correction for regime-conditional
# coverage.
raw_cov, raw_width = coverage_width(q_test[:, 9], q_test[:, 89], y_test)
cqr = conformal_cqr(q_oof, y_dev, q_test, alpha=0.2)
cqr_cov, cqr_width = coverage_width(cqr.lower, cqr.upper, y_test)
mondrian = conformal_mondrian(
    q_oof, y_dev, q_test,
    group_cal=np.median(q_oof, axis=1),
    group_test=np.median(q_test, axis=1),
    alpha=0.2, n_groups=5,
)
mond_cov, mond_width = coverage_width(mondrian.lower, mondrian.upper, y_test)

print(f"\nP10-P90 interval on test (nominal coverage 0.80):")
print(f"  raw       coverage {raw_cov:.3f}, mean width {raw_width:.1f}")
print(f"  CQR       coverage {cqr_cov:.3f}, mean width {cqr_width:.1f} "
      f"(correction {cqr.correction:.1f}, "
      f"raw calibration coverage {cqr.raw_cal_coverage:.3f})")
print(f"  Mondrian  coverage {mond_cov:.3f}, mean width {mond_width:.1f} "
      f"(per-quintile corrections "
      f"{np.round(mondrian.corrections, 1).tolist()})")
