# SPDX-License-Identifier: Apache-2.0
"""Classification helpers for kogumo, up to 10 labels.

Kogumo classification is the same shrunk Kumo Tabular Small backbone
as regression with the upstream 10-class head; binary is the K=2
special case, not a separate design. Nano classification weights
are published (``Nanite-Labs/nanites-kogumo-nano-tabular-
classification``, pinned revision in ``kogumo.config``) and download
by default; atto is still in training:

* ``KogumoClassifier()`` downloads nano ``model.safetensors`` on
  first use and caches it through huggingface_hub.
* ``KogumoClassifier(checkpoint="...")`` loads a local classification
  checkpoint (``.safetensors`` or ``.pt``) through
  ``NanoKumoClassifier``; required for atto until it publishes.
* ``KogumoClassifier(backend=...)`` accepts any object with
  ``predict_proba_context(X_context, y_codes, X_query) -> [n, K]``
  probabilities (or a plain callable with that signature).
* ``StubClassifierBackend`` is a deterministic centroid-softmax
  stand-in for tests, examples, and API development. It is not a
  checkpoint and its numbers mean nothing.

The helper surface mirrors the regression extensions, translated:
quantiles become calibrated probabilities, pinball becomes log loss
(Brier secondary, AUC tertiary), conformal intervals become
conformal prediction sets (APS/RAPS), residual boosting becomes
gated log-odds boosting (binary logistic hgb.cpp core, one booster
per class one-vs-rest for multiclass), Caruana selection runs on
log loss, and fine-tuning / distillation / stage-3 diet use
cross-entropy with held-out-table log-loss selection.

Honesty rules carry over: calibration, gating, ensemble selection,
and conformal scores all rest on out-of-fold or held-out
probabilities, never in-context predictions. Selection metric is
log loss by default; accuracy on imbalanced data is not a metric,
it is a trap. Calibrate before thresholding, and state the costs
before picking a threshold.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted

from kogumo.config import (CLS_TIERS, HF_CLASSIFICATION_REPOS,
                           HF_CLASSIFICATION_REVISIONS, MAX_CLASSES,
                           PUBLISHED_CLS_TIERS)
from kogumo.hgb import HGBClassifier
from kogumo.sklearn_api import _as_numeric_matrix

__all__ = [
    "MAX_CLASSES", "CLS_TIERS",
    "StubClassifierBackend", "KogumoClassifier",
    "encode_labels", "validate_proba", "softmax", "log_loss",
    "brier_score", "expected_calibration_error", "reliability_table",
    "classification_metrics", "auc_ovr",
    "ProbabilityCalibrator", "fit_calibrator", "CalibratedClassifier",
    "LogOddsBoostingClassifier", "CaruanaClassifier",
    "conformal_scores", "conformal_quantile", "conformal_sets",
    "ConformalClassifier",
    "threshold_tune", "decision_curve", "expected_cost_predict",
    "class_weights", "prior_correction", "balanced_context_indices",
    "finetune_classifier", "diet_classifier",
    "permutation_importance_classifier",
    "partial_dependence_classifier",
    "classification_calibration_report",
]

_EPS = 1e-15


# -- label and probability plumbing ------------------------------------


def encode_labels(y, classes=None):
    """Return (codes int array, classes array). K must be in [2, 10]."""
    values = np.asarray(y).ravel()
    if values.shape[0] == 0:
        raise ValueError("y is empty")
    if classes is None:
        classes = np.unique(values)
    else:
        classes = np.asarray(classes)
    if not 2 <= len(classes) <= MAX_CLASSES:
        raise ValueError(
            f"kogumo classification supports 2 to {MAX_CLASSES} "
            f"classes, got {len(classes)}")
    lookup = {c: i for i, c in enumerate(classes.tolist())}
    try:
        codes = np.array([lookup[v] for v in values.tolist()],
                         dtype=np.int64)
    except KeyError as exc:
        raise ValueError(
            f"y contains label {exc.args[0]!r} not in classes "
            f"{classes.tolist()}") from exc
    return codes, classes


def validate_proba(proba, n_classes=None, *, renormalize=True):
    """Validate an [n, K] probability matrix; return float64 copy."""
    p = np.asarray(proba, dtype=np.float64)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    if p.ndim != 2:
        raise ValueError(f"proba must be 2d [n, K], got shape {p.shape}")
    if not 2 <= p.shape[1] <= MAX_CLASSES:
        raise ValueError(
            f"proba must have 2 to {MAX_CLASSES} columns, "
            f"got {p.shape[1]}")
    if n_classes is not None and p.shape[1] != n_classes:
        raise ValueError(
            f"proba has {p.shape[1]} columns, expected {n_classes}")
    if not np.all(np.isfinite(p)):
        raise ValueError("proba contains NaN or inf")
    if np.any(p < -1e-9):
        raise ValueError("proba contains negative entries")
    p = np.clip(p, 0.0, None)
    row_sums = p.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("proba has a row summing to zero")
    if renormalize:
        p = p / row_sums
    return p


def softmax(logits, temperature=1.0):
    """Row-wise softmax of [n, K] logits at a temperature."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _codes_and_proba(y, proba):
    p = validate_proba(proba)
    codes, _ = encode_labels(y, classes=np.arange(p.shape[1])
                              if _looks_like_codes(y, p.shape[1])
                              else None)
    if codes.shape[0] != p.shape[0]:
        raise ValueError("y and proba length mismatch")
    return codes, p


def _looks_like_codes(y, k):
    values = np.asarray(y).ravel()
    return (np.issubdtype(values.dtype, np.integer)
            and values.min() >= 0 and values.max() < k)


# -- metrics ------------------------------------------------------------


def log_loss(y, proba, sample_weight=None):
    """Mean negative log probability of the true class. Primary metric."""
    codes, p = _codes_and_proba(y, proba)
    losses = -np.log(np.clip(p[np.arange(len(codes)), codes], _EPS, 1.0))
    if sample_weight is None:
        return float(losses.mean())
    w = np.asarray(sample_weight, dtype=np.float64).ravel()
    return float(np.average(losses, weights=w))


def brier_score(y, proba):
    """Multiclass Brier score: mean squared error against one-hot."""
    codes, p = _codes_and_proba(y, proba)
    one_hot = np.eye(p.shape[1])[codes]
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def reliability_table(y, proba, n_bins=10):
    """Per-bin predicted vs observed frequency, top-label and per class.

    Returns a DataFrame with one row per (class, bin) plus
    ``class == "top"`` rows for the argmax confidence. Empty bins are
    dropped. This is the data behind the calibration plot; the frame
    is the source of truth.
    """
    codes, p = _codes_and_proba(y, proba)
    rows = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    def add(label, pred, observed):
        idx = np.clip(np.digitize(pred, edges[1:-1]), 0, n_bins - 1)
        for b in range(n_bins):
            mask = idx == b
            if not np.any(mask):
                continue
            rows.append({
                "class": label, "bin": b,
                "bin_lower": edges[b], "bin_upper": edges[b + 1],
                "mean_predicted": float(pred[mask].mean()),
                "observed_frequency": float(observed[mask].mean()),
                "count": int(mask.sum()),
            })

    top = p.max(axis=1)
    add("top", top, (p.argmax(axis=1) == codes).astype(float))
    for k in range(p.shape[1]):
        add(k, p[:, k], (codes == k).astype(float))
    return pd.DataFrame(rows)


def expected_calibration_error(y, proba, n_bins=10):
    """Top-label ECE: count-weighted |predicted - observed| per bin."""
    table = reliability_table(y, proba, n_bins=n_bins)
    top = table[table["class"] == "top"]
    weights = top["count"] / top["count"].sum()
    return float(np.sum(weights * np.abs(
        top["mean_predicted"] - top["observed_frequency"])))


def auc_ovr(y, proba):
    """Macro one-vs-rest AUC (rank statistic, ties averaged)."""
    codes, p = _codes_and_proba(y, proba)
    aucs = []
    for k in range(p.shape[1]):
        pos = p[codes == k, k]
        neg = p[codes != k, k]
        if len(pos) == 0 or len(neg) == 0:
            continue
        order = np.argsort(np.concatenate([pos, neg]),
                           kind="mergesort")
        ranks = np.empty(len(order), dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1)
        # Average ranks within ties.
        values = np.concatenate([pos, neg])[order]
        sorted_ranks = ranks[order]
        i = 0
        while i < len(values):
            j = i
            while j + 1 < len(values) and values[j + 1] == values[i]:
                j += 1
            if j > i:
                sorted_ranks[i:j + 1] = sorted_ranks[i:j + 1].mean()
            i = j + 1
        ranks[order] = sorted_ranks
        rank_pos = ranks[:len(pos)].sum()
        aucs.append((rank_pos - len(pos) * (len(pos) + 1) / 2)
                    / (len(pos) * len(neg)))
    return float(np.mean(aucs)) if aucs else float("nan")


def classification_metrics(y, proba, n_bins=10):
    """Log loss, Brier, ECE, macro AUC, accuracy, top-2 accuracy."""
    codes, p = _codes_and_proba(y, proba)
    order = np.argsort(-p, axis=1)
    metrics = {
        "log_loss": log_loss(codes, p),
        "brier": brier_score(codes, p),
        "ece": expected_calibration_error(codes, p, n_bins=n_bins),
        "auc_ovr": auc_ovr(codes, p),
        "accuracy": float(np.mean(order[:, 0] == codes)),
        "n": int(len(codes)),
        "n_classes": int(p.shape[1]),
    }
    if p.shape[1] > 2:
        metrics["top2_accuracy"] = float(np.mean(
            np.any(order[:, :2] == codes[:, None], axis=1)))
    return metrics


def classification_calibration_report(y, proba, n_bins=10):
    """Metrics dict plus reliability table, for eyeballing calibration."""
    return {
        "metrics": classification_metrics(y, proba, n_bins=n_bins),
        "reliability": reliability_table(y, proba, n_bins=n_bins),
    }


# -- calibration --------------------------------------------------------
#
# Temperature (one parameter, safest on small calibration sets),
# vector scaling (per-class temperature and bias on log-probabilities),
# Dirichlet calibration (full linear map on log-probabilities, needs
# data), Platt and isotonic one-vs-rest for binary. ``method="auto"``
# picks by cross-validated log loss inside the calibration set, with
# simpler methods winning ties. Fit calibrators on held-out or OOF
# probabilities only.


@dataclass
class ProbabilityCalibrator:
    """Fitted probability calibrator. ``transform(proba) -> proba``."""

    method: str
    n_classes: int
    temperature: float = 1.0
    weights: np.ndarray | None = None      # vector/Dirichlet linear map
    bias: np.ndarray | None = None
    platt: tuple | None = None             # (a, b) binary
    isotonic: tuple | None = None          # (x thresholds, y values)
    scores: dict = field(default_factory=dict)

    def transform(self, proba):
        p = validate_proba(proba, self.n_classes)
        if self.method == "none":
            return p
        if self.method == "temperature":
            return softmax(np.log(np.clip(p, _EPS, 1.0)),
                           temperature=self.temperature)
        if self.method in ("vector", "dirichlet"):
            logits = np.log(np.clip(p, _EPS, 1.0)) @ self.weights \
                + self.bias
            return softmax(logits)
        if self.method == "platt":
            a, b = self.platt
            p1 = 1.0 / (1.0 + np.exp(
                -(a * np.log(np.clip(p[:, 1], _EPS, 1 - _EPS)
                             / np.clip(p[:, 0], _EPS, 1 - _EPS)) + b)))
            return np.column_stack([1.0 - p1, p1])
        if self.method == "isotonic":
            xs, ys = self.isotonic
            p1 = np.interp(p[:, 1], xs, ys)
            p1 = np.clip(p1, 0.0, 1.0)
            return np.column_stack([1.0 - p1, p1])
        raise ValueError(f"unknown calibration method {self.method!r}")


def _fit_temperature(codes, p):
    logits = np.log(np.clip(p, _EPS, 1.0))
    grid = np.concatenate([[0.25, 0.5, 0.75],
                           np.linspace(0.8, 3.0, 45),
                           [3.5, 4.0, 5.0]])
    losses = [log_loss(codes, softmax(logits, temperature=t))
              for t in grid]
    return float(grid[int(np.argmin(losses))])


def _fit_linear_calibrator(codes, p, full, l2=1.0, steps=300, lr=0.1):
    """Vector (diagonal) or Dirichlet (full) map on log-probabilities.

    Plain full-batch gradient descent with L2 pull toward identity,
    deterministic, no scipy dependency. Log-probabilities are
    centered per row first so the map is identifiable.
    """
    k = p.shape[1]
    z = np.log(np.clip(p, _EPS, 1.0))
    z = z - z.mean(axis=1, keepdims=True)
    one_hot = np.eye(k)[codes]
    if full:
        w = np.eye(k)
    else:
        w = np.ones(k)
    b = np.zeros(k)
    n = len(codes)
    for _ in range(steps):
        logits = z @ w + b if full else z * w + b
        prob = softmax(logits)
        grad = (prob - one_hot) / n
        grad_b = grad.sum(axis=0) + l2 * b / n
        if full:
            grad_w = z.T @ grad + l2 * (w - np.eye(k)) / n
            w -= lr * grad_w
        else:
            grad_w = np.sum(z * grad, axis=0) + l2 * (w - 1.0) / n
            w -= lr * grad_w
        b -= lr * grad_b
    if not full:
        w = np.diag(w)
    return w, b


def _fit_platt(codes, p):
    """Logistic regression on the binary log-odds, Newton steps."""
    x = np.log(np.clip(p[:, 1], _EPS, 1 - _EPS)
               / np.clip(p[:, 0], _EPS, 1 - _EPS))
    y = codes.astype(np.float64)
    a, b = 1.0, 0.0
    for _ in range(50):
        prob = 1.0 / (1.0 + np.exp(-(a * x + b)))
        w = np.clip(prob * (1 - prob), 1e-9, None)
        grad = np.array([np.sum((prob - y) * x), np.sum(prob - y)])
        hess = np.array([[np.sum(w * x * x), np.sum(w * x)],
                         [np.sum(w * x), np.sum(w)]])
        hess[0, 0] += 1e-6
        hess[1, 1] += 1e-6
        step = np.linalg.solve(hess, grad)
        a -= step[0]
        b -= step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(a), float(b)


def _fit_isotonic(codes, p):
    """Pool-adjacent-violators isotonic regression, binary OvR."""
    order = np.argsort(p[:, 1], kind="mergesort")
    x = p[order, 1]
    y = codes[order].astype(np.float64)
    # PAVA with block weights.
    values, weights, starts = [], [], []
    for i, yi in enumerate(y):
        values.append(yi)
        weights.append(1.0)
        starts.append(i)
        while len(values) > 1 and values[-2] > values[-1]:
            w = weights[-2] + weights[-1]
            v = (values[-2] * weights[-2]
                 + values[-1] * weights[-1]) / w
            values[-2:] = [v]
            weights[-2:] = [w]
            starts.pop()
    fitted = np.empty(len(y))
    bounds = starts + [len(y)]
    for v, lo, hi in zip(values, bounds[:-1], bounds[1:]):
        fitted[lo:hi] = v
    return x, np.clip(fitted, 0.0, 1.0)


_CALIBRATION_METHODS = ("temperature", "vector", "dirichlet",
                        "platt", "isotonic")


def _fit_one_calibrator(method, codes, p):
    k = p.shape[1]
    if method == "none":
        return ProbabilityCalibrator("none", k)
    if method == "temperature":
        return ProbabilityCalibrator(
            "temperature", k, temperature=_fit_temperature(codes, p))
    if method == "vector":
        w, b = _fit_linear_calibrator(codes, p, full=False)
        return ProbabilityCalibrator("vector", k, weights=w, bias=b)
    if method == "dirichlet":
        w, b = _fit_linear_calibrator(codes, p, full=True)
        return ProbabilityCalibrator("dirichlet", k, weights=w, bias=b)
    if method == "platt":
        if k != 2:
            raise ValueError("platt calibration is binary only; "
                             "use vector or dirichlet for multiclass")
        return ProbabilityCalibrator("platt", k,
                                     platt=_fit_platt(codes, p))
    if method == "isotonic":
        if k != 2:
            raise ValueError("isotonic calibration is binary only; "
                             "use vector or dirichlet for multiclass")
        return ProbabilityCalibrator("isotonic", k,
                                     isotonic=_fit_isotonic(codes, p))
    raise ValueError(f"method must be one of {_CALIBRATION_METHODS} "
                     f"or 'auto'/'none', got {method!r}")


def fit_calibrator(y, proba, method="auto", cv=5, random_state=0):
    """Fit a probability calibrator on held-out/OOF probabilities.

    ``method="auto"`` scores temperature, vector, Dirichlet (and
    Platt/isotonic when binary) by cross-validated log loss inside
    the calibration set and refits the winner on all of it. Simpler
    methods win near-ties (within 1e-4), because a calibrator that
    overfits its calibration set is worse than none.
    """
    codes, p = _codes_and_proba(y, proba)
    if method != "auto":
        return _fit_one_calibrator(method, codes, p)
    candidates = ["temperature", "vector", "dirichlet"]
    if p.shape[1] == 2:
        candidates += ["platt", "isotonic"]
    splitter = StratifiedKFold(n_splits=min(cv, np.min(
        np.bincount(codes, minlength=p.shape[1]))),
        shuffle=True, random_state=random_state)
    scores = {}
    for candidate in candidates:
        losses = []
        for train_idx, test_idx in splitter.split(p, codes):
            cal = _fit_one_calibrator(candidate, codes[train_idx],
                                      p[train_idx])
            losses.append(log_loss(codes[test_idx],
                                   cal.transform(p[test_idx])))
        scores[candidate] = float(np.mean(losses))
    best = min(scores.values())
    winner = next(c for c in candidates if scores[c] <= best + 1e-4)
    calibrator = _fit_one_calibrator(winner, codes, p)
    calibrator.scores = scores
    return calibrator


# -- conformal prediction sets (APS / RAPS) -----------------------------
#
# The classification analogue of conformal intervals: a set of labels
# that contains the true label with probability at least 1 - alpha,
# marginal over calibration and test draws, assuming exchangeability.
# APS scores sum sorted probabilities down to the true class; RAPS
# adds a regularization penalty on set size beyond k_reg, which
# shrinks sets when the model is confident. Scores here are
# deterministic (no randomization tie-break), so coverage is
# conservative by at most one calibration row.


def conformal_scores(y, proba, method="aps", k_reg=1, lam=0.01):
    """APS/RAPS conformity scores of calibration rows."""
    codes, p = _codes_and_proba(y, proba)
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    rank = np.argmax(order == codes[:, None], axis=1)  # 0-based
    cumulative = np.cumsum(sorted_p, axis=1)
    scores = cumulative[np.arange(len(codes)), rank]
    if method == "raps":
        penalty = lam * np.maximum(rank + 1 - k_reg, 0)
        scores = scores + penalty
    elif method != "aps":
        raise ValueError(f"method must be 'aps' or 'raps', got {method!r}")
    return scores


def conformal_quantile(scores, alpha=0.1):
    """Finite-sample conformal quantile at miscoverage alpha."""
    scores = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    if len(scores) == 0:
        raise ValueError("no calibration scores")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    level = int(np.ceil((len(scores) + 1) * (1.0 - alpha)))
    level = min(max(level, 1), len(scores))
    return float(scores[level - 1])


def conformal_sets(proba, quantile, method="aps", k_reg=1, lam=0.01):
    """Boolean [n, K] prediction-set membership at a calibrated quantile.

    Classes enter in descending probability order until the
    cumulative score reaches the quantile; the top class is always
    included, so sets are never empty.
    """
    p = validate_proba(proba)
    order = np.argsort(-p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    cumulative = np.cumsum(sorted_p, axis=1)
    if method == "raps":
        ranks = np.arange(1, p.shape[1] + 1)
        cumulative = cumulative + lam * np.maximum(ranks - k_reg, 0)
    elif method != "aps":
        raise ValueError(f"method must be 'aps' or 'raps', got {method!r}")
    # Include class j if cumulative before it is below the quantile.
    before = np.column_stack(
        [np.zeros(len(p)), cumulative[:, :-1]])
    include_sorted = before < quantile
    include_sorted[:, 0] = True
    sets = np.zeros_like(include_sorted)
    np.put_along_axis(sets, order, include_sorted, axis=1)
    return sets


# -- threshold, cost, decision curve ------------------------------------


def threshold_tune(y, proba, criterion="youden", cost_fp=1.0,
                   cost_fn=1.0):
    """Pick a binary decision threshold on held-out probabilities.

    Criteria: ``"youden"`` (sensitivity + specificity - 1),
    ``"f1"``, or ``"cost"`` (minimize cost_fp * FP + cost_fn * FN;
    state your costs, they are the decision). Returns a dict with
    the threshold and the confusion counts at it. Tuning a threshold
    on the same rows you report performance on is optimistic; tune
    on held-out rows.
    """
    codes, p = _codes_and_proba(y, proba)
    if p.shape[1] != 2:
        raise ValueError("threshold_tune is binary; multiclass uses "
                         "expected_cost_predict with a cost matrix")
    p1 = p[:, 1]
    candidates = np.unique(np.concatenate([[0.0], p1, [1.0]]))
    best = None
    for threshold in candidates:
        pred = p1 >= threshold
        tp = int(np.sum(pred & (codes == 1)))
        fp = int(np.sum(pred & (codes == 0)))
        fn = int(np.sum(~pred & (codes == 1)))
        tn = int(np.sum(~pred & (codes == 0)))
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = (2 * precision * sensitivity / (precision + sensitivity)
              if precision + sensitivity else 0.0)
        cost = cost_fp * fp + cost_fn * fn
        if criterion == "youden":
            score = sensitivity + specificity - 1.0
            better = best is None or score > best["score"]
        elif criterion == "f1":
            score = f1
            better = best is None or score > best["score"]
        elif criterion == "cost":
            score = -cost
            better = best is None or score > best["score"]
        else:
            raise ValueError(
                f"criterion must be youden/f1/cost, got {criterion!r}")
        if better:
            best = {"threshold": float(threshold), "criterion": criterion,
                    "score": float(score), "tp": tp, "fp": fp,
                    "fn": fn, "tn": tn,
                    "sensitivity": sensitivity,
                    "specificity": specificity, "precision": precision,
                    "f1": f1, "cost": float(cost)}
    return best


def decision_curve(y, proba, thresholds=None):
    """Net benefit across threshold probabilities (binary).

    Net benefit = TP/n - FP/n * pt/(1-pt), the standard decision
    curve quantity, with treat-all and treat-none references. A model
    is useful at thresholds where its curve sits above both.
    """
    codes, p = _codes_and_proba(y, proba)
    if p.shape[1] != 2:
        raise ValueError("decision_curve is binary")
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    n = len(codes)
    prevalence = codes.mean()
    rows = []
    for pt in thresholds:
        pred = p[:, 1] >= pt
        tp = np.sum(pred & (codes == 1)) / n
        fp = np.sum(pred & (codes == 0)) / n
        odds = pt / (1.0 - pt)
        rows.append({
            "threshold": float(pt),
            "net_benefit": float(tp - fp * odds),
            "treat_all": float(prevalence - (1 - prevalence) * odds),
            "treat_none": 0.0,
        })
    return pd.DataFrame(rows)


def expected_cost_predict(proba, cost_matrix):
    """Argmin expected cost decisions. cost_matrix[i, j] = cost of
    predicting j when the true class is i. Returns class codes."""
    p = validate_proba(proba)
    costs = np.asarray(cost_matrix, dtype=np.float64)
    if costs.shape != (p.shape[1], p.shape[1]):
        raise ValueError(
            f"cost_matrix must be [{p.shape[1]}, {p.shape[1]}], "
            f"got {costs.shape}")
    return np.argmin(p @ costs, axis=1)


# -- class imbalance ------------------------------------------------------


def class_weights(y, mode="balanced"):
    """Per-class weights: balanced (n / (K * n_k)) or sqrt-balanced."""
    codes, classes = encode_labels(y)
    counts = np.bincount(codes, minlength=len(classes)).astype(float)
    if np.any(counts == 0):
        raise ValueError("every class needs at least one row")
    if mode == "balanced":
        weights = len(codes) / (len(classes) * counts)
    elif mode == "sqrt":
        weights = np.sqrt(len(codes) / (len(classes) * counts))
    elif mode == "none":
        weights = np.ones(len(classes))
    else:
        raise ValueError(f"mode must be balanced/sqrt/none, got {mode!r}")
    return weights


def prior_correction(proba, source_prior, target_prior):
    """Adjust probabilities from source class prior to target prior.

    p_target(k) proportional to p_source(k) * target_k / source_k.
    Use when the context/training mix differs from deployment mix;
    recalibrate afterwards if you can.
    """
    p = validate_proba(proba)
    source = np.asarray(source_prior, dtype=np.float64).ravel()
    target = np.asarray(target_prior, dtype=np.float64).ravel()
    if len(source) != p.shape[1] or len(target) != p.shape[1]:
        raise ValueError("priors must match the number of classes")
    if np.any(source <= 0) or np.any(target < 0) or target.sum() <= 0:
        raise ValueError("source prior must be positive, target "
                         "nonnegative with positive sum")
    adjusted = p * (target / source)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def balanced_context_indices(y, max_rows=None, random_state=0):
    """Indices for a class-balanced context subsample.

    In-context models inherit the context class mix; when deployment
    is balanced but labeled rows are not, cap each class at the
    minority count (or ``max_rows // K``) instead of letting the
    majority class swamp the context. Returns shuffled indices.
    """
    codes, classes = encode_labels(y)
    rng = np.random.default_rng(random_state)
    per_class = [np.where(codes == k)[0] for k in range(len(classes))]
    cap = min(len(idx) for idx in per_class)
    if max_rows is not None:
        cap = min(cap, max(1, int(max_rows) // len(classes)))
    picked = np.concatenate([
        rng.choice(idx, size=cap, replace=False) for idx in per_class])
    rng.shuffle(picked)
    return picked


# -- backends and the classifier estimator -------------------------------
#
# Backend contract: ``predict_proba_context(X_context, y_codes,
# X_query)`` returns an [n_query, K] probability matrix whose columns
# follow the sorted class codes 0..K-1 of the context labels. A plain
# callable with that signature works too. The checkpoint backend is
# NanoKumoClassifier; the stub backend keeps every helper testable
# while atto classification weights finish training.



def _reorder_class_columns(out, k):
    """Return out.numerical columns in class-code order 0..k-1.

    sdm's classification recipe shuffles category order per
    estimator and labels output columns with the class code each
    column holds (e.g. ('4', '0', '1', '2', '3')); the numeric
    matrix alone is permuted. Ignoring the labels silently rotates
    every multiclass probability. Regression quantile columns are
    positional, classification columns are not.
    """
    import torch

    from sdm import Stype

    values = out.numerical.float()
    labels = [int(c) for c in out.columns[Stype.numerical]]
    if labels == list(range(k)):
        return values
    if sorted(labels) != list(range(k)):
        raise ValueError(
            f"classification output columns {labels} do not cover "
            f"class codes 0..{k - 1}")
    order = torch.tensor([labels.index(c) for c in range(k)],
                         device=values.device)
    return values.index_select(-1, order)


class StubClassifierBackend:
    """Deterministic centroid-softmax stand-in backend.

    Standardizes features on the context, scores query rows by
    negative squared distance to per-class centroids, softmaxes.
    For tests, examples, and wiring the helper surface without a
    checkpoint download. Not a foundation model; do not
    report its numbers as kogumo performance.
    """

    def __init__(self, temperature=1.0):
        self.temperature = temperature

    def predict_proba_context(self, X_context, y_codes, X_query):
        X_context = np.asarray(X_context, dtype=np.float64)
        X_query = np.asarray(X_query, dtype=np.float64)
        codes = np.asarray(y_codes).ravel()
        k = int(codes.max()) + 1
        center = np.nanmean(X_context, axis=0)
        scale = np.nanstd(X_context, axis=0)
        scale[scale == 0] = 1.0
        ctx = np.where(np.isfinite(X_context), X_context, center)
        qry = np.where(np.isfinite(X_query), X_query, center)
        ctx = (ctx - center) / scale
        qry = (qry - center) / scale
        centroids = np.zeros((k, X_context.shape[1]))
        for cls in range(k):
            rows = ctx[codes == cls]
            centroids[cls] = rows.mean(axis=0) if len(rows) else 0.0
        dist = np.sum((qry[:, None, :] - centroids[None, :, :]) ** 2,
                      axis=2)
        return softmax(-dist / max(X_context.shape[1], 1),
                       temperature=self.temperature)


class _CheckpointBackend:
    """Adapter from NanoKumoClassifier to the backend contract."""

    def __init__(self, tier="nano", checkpoint=None, device=None,
                 num_estimators=8, random_state=None):
        self.tier = tier
        self.checkpoint = checkpoint
        self.device = device
        self.num_estimators = num_estimators
        self.random_state = random_state
        self._model = None
        self._context_key = None

    def _load(self):
        if self._model is None:
            import torch

            from kogumo.model import NanoKumoClassifier

            device = self.device or (
                "cuda" if torch.cuda.is_available() else "cpu")
            self._device = device
            if self.checkpoint is not None:
                self._model = NanoKumoClassifier(
                    config=self.tier, checkpoint=self.checkpoint,
                    device=device)
            else:
                # Published tier (nano): pinned safetensors download,
                # cached by huggingface_hub after first use.
                self._model = NanoKumoClassifier.from_pretrained(
                    config=self.tier, device=device)
            self._model.eval()
        return self._model

    def predict_proba_context(self, X_context, y_codes, X_query):
        import torch

        import sdm

        model = self._load()
        device = self._device
        n_features = X_context.shape[1]
        names = [f"x{i}" for i in range(n_features)]
        stypes = {c: "numerical" for c in names}

        def x_table(matrix):
            return sdm.TableTensor.from_pandas(
                pd.DataFrame(matrix, columns=names), stypes=stypes,
                device=device)

        generator = None
        if self.random_state is not None:
            generator = torch.Generator(device=device).manual_seed(
                int(self.random_state))
        y_frame = pd.DataFrame(
            {"target": pd.Categorical(np.asarray(y_codes).ravel())})
        y_table = sdm.TableTensor.from_pandas(
            y_frame, stypes={"target": "categorical"}, device=device)
        chunks = []
        with torch.inference_mode():
            model.fit(x=x_table(X_context), y=y_table,
                      num_estimators=int(self.num_estimators),
                      generator=generator)
            for start in range(0, len(X_query), 1024):
                out = model.predict(
                    x_table(X_query[start:start + 1024]))
                chunks.append(_reorder_class_columns(
                    out, int(np.max(y_codes)) + 1).cpu().numpy())
        if not chunks:
            k = int(np.max(y_codes)) + 1
            return np.empty((0, k))
        return validate_proba(np.vstack(chunks))


def _resolve_backend(backend, tier, checkpoint, device,
                     num_estimators, random_state):
    if backend is not None:
        return backend
    if checkpoint is not None or tier in PUBLISHED_CLS_TIERS:
        return _CheckpointBackend(tier, checkpoint, device,
                                  num_estimators, random_state)
    planned = HF_CLASSIFICATION_REPOS.get(tier, "nano/atto")
    raise ValueError(
        f"no published classification checkpoint for {tier!r} yet "
        f"(atto is in training; planned repo {planned} is a "
        "placeholder, not downloadable): pass checkpoint=<local "
        "file> or backend=<object with predict_proba_context> "
        "(StubClassifierBackend for wiring/tests), or use "
        "tier='nano' for the published checkpoint")


def _backend_proba(backend, X_context, y_codes, X_query):
    fn = getattr(backend, "predict_proba_context", None)
    if fn is None and callable(backend):
        fn = backend
    if fn is None:
        raise TypeError(
            "backend must expose predict_proba_context(X_context, "
            "y_codes, X_query) or be callable with that signature")
    return validate_proba(fn(X_context, y_codes, X_query))


class KogumoClassifier(ClassifierMixin, BaseEstimator):
    """Kogumo classification estimator, 2 to 10 classes.

    ``use(X, y)`` / ``fit(X, y)`` store labeled rows as context; no
    parameters train. ``predict_proba`` returns [n, K] probabilities
    in ``classes_`` order, ``predict`` applies ``threshold`` for
    binary problems and argmax (or ``cost_matrix`` expected-cost
    decisions) for multiclass, ``predict_topk`` returns the top-k
    labels and probabilities.

    Parameters
    ----------
    tier : {"nano", "atto"}, default="nano"
        Classification checkpoint tier. Nano weights are published
        and download by default; atto is in training and needs a
        local ``checkpoint`` or ``backend``. Other tiers have no
        classification checkpoint.
    checkpoint : str or None
        Local classification checkpoint file (.safetensors or .pt).
        Overrides the nano download; required for atto unless
        ``backend`` is given.
    backend : object or callable or None
        Adapter with ``predict_proba_context``; see module docstring.
        ``StubClassifierBackend()`` for tests and examples.
    num_estimators, context_size, device, random_state :
        As ``KogumoRegressor``. Context cap defaults to 4096 rows;
        when context exceeds the cap the most recent rows are kept,
        unless ``balanced_context=True`` subsamples class-balanced.
    threshold : float, default=0.5
        Binary decision threshold on P(classes_[1]).
    cost_matrix : array-like or None
        [K, K] costs, cost_matrix[i, j] = cost of predicting j when
        truth is i. Overrides threshold/argmax in ``predict``.
    class_weight : {"balanced", "sqrt", None}
        Reweight predicted probabilities by class weights (prior
        correction toward the weighted mix). Applied in
        ``predict_proba``; calibrate after, not before.
    balanced_context : bool, default=False
        Subsample context class-balanced when capping.
    """

    def __init__(self, tier="nano", checkpoint=None, backend=None,
                 num_estimators=8, context_size=None, device=None,
                 random_state=None, threshold=0.5, cost_matrix=None,
                 class_weight=None, balanced_context=False):
        self.tier = tier
        self.checkpoint = checkpoint
        self.backend = backend
        self.num_estimators = num_estimators
        self.context_size = context_size
        self.device = device
        self.random_state = random_state
        self.threshold = threshold
        self.cost_matrix = cost_matrix
        self.class_weight = class_weight
        self.balanced_context = balanced_context

    def fit(self, X, y):
        if self.tier not in CLS_TIERS and self.backend is None \
                and self.checkpoint is None:
            raise ValueError(
                f"classification tiers are {CLS_TIERS}, got "
                f"{self.tier!r}")
        matrix, names = _as_numeric_matrix(X)
        if matrix.shape[0] < 2 or matrix.shape[1] < 1:
            raise ValueError("fit needs >= 2 rows and >= 1 feature")
        codes, classes = encode_labels(y)
        if len(codes) != matrix.shape[0]:
            raise ValueError("X and y length mismatch")
        if len(np.unique(codes)) < 2:
            raise ValueError("fit needs at least 2 classes present")
        cap = int(self.context_size) if self.context_size else 4096
        if matrix.shape[0] > cap:
            if self.balanced_context:
                idx = balanced_context_indices(
                    codes, max_rows=cap,
                    random_state=self.random_state or 0)
                idx = np.sort(idx)
            else:
                idx = np.arange(matrix.shape[0] - cap, matrix.shape[0])
            # Keep every class represented after capping.
            missing = set(range(len(classes))) - set(codes[idx].tolist())
            if missing:
                extra = [int(np.where(codes == k)[0][-1])
                         for k in sorted(missing)]
                idx = np.sort(np.concatenate([idx, extra]))
            matrix, codes = matrix[idx], codes[idx]
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = matrix.shape[1]
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.X_context_ = matrix
        self.y_context_ = codes
        self.n_context_ = int(matrix.shape[0])
        self.class_prior_ = np.bincount(
            codes, minlength=len(classes)) / len(codes)
        self.backend_ = _resolve_backend(
            self.backend, self.tier, self.checkpoint, self.device,
            self.num_estimators, self.random_state)
        return self

    def use(self, X, y):
        """Use the pretrained model on labeled rows. Alias of fit()."""
        return self.fit(X, y)

    def _validate_query(self, X):
        matrix, names = _as_numeric_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {matrix.shape[1]} features, fit saw "
                f"{self.n_features_in_}")
        fitted = getattr(self, "feature_names_in_", None)
        if fitted is not None and names is not None \
                and names != list(fitted):
            raise ValueError(
                "Feature names must match those seen during fit, in "
                f"the same order. Fitted: {list(fitted)}. Got: {names}.")
        return matrix

    def predict_proba(self, X):
        check_is_fitted(self)
        matrix = self._validate_query(X)
        proba = _backend_proba(self.backend_, self.X_context_,
                               self.y_context_, matrix)
        if proba.shape[1] != self.n_classes_:
            raise ValueError(
                f"backend returned {proba.shape[1]} probability "
                f"columns, expected {self.n_classes_}")
        if self.class_weight is not None:
            weights = class_weights(self.y_context_,
                                    mode=self.class_weight)
            proba = prior_correction(
                proba, self.class_prior_,
                self.class_prior_ * weights)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        if self.cost_matrix is not None:
            codes = expected_cost_predict(proba, self.cost_matrix)
        elif self.n_classes_ == 2:
            codes = (proba[:, 1] >= self.threshold).astype(int)
        else:
            codes = np.argmax(proba, axis=1)
        return self.classes_[codes]

    def predict_topk(self, X, k=3):
        """Top-k labels and probabilities per row, descending."""
        proba = self.predict_proba(X)
        k = min(int(k), self.n_classes_)
        order = np.argsort(-proba, axis=1)[:, :k]
        labels = self.classes_[order]
        probs = np.take_along_axis(proba, order, axis=1)
        return labels, probs


# -- estimator wrappers ---------------------------------------------------


def _oof_proba(estimator, X, codes, cv, random_state):
    """Out-of-fold probabilities from clones of estimator."""
    matrix, _ = _as_numeric_matrix(X)
    k = int(codes.max()) + 1
    min_count = np.min(np.bincount(codes, minlength=k))
    n_splits = min(int(cv), int(min_count))
    if n_splits < 2:
        raise ValueError("need at least 2 rows per class for OOF folds")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                               random_state=random_state)
    oof = np.zeros((len(codes), k))
    for train_idx, test_idx in splitter.split(matrix, codes):
        fold = clone(estimator)
        fold.fit(matrix[train_idx], codes[train_idx])
        proba = fold.predict_proba(matrix[test_idx])
        # Align columns if a fold somehow saw fewer classes.
        fold_classes = np.asarray(fold.classes_)
        for j, cls in enumerate(fold_classes):
            oof[test_idx, int(cls)] = proba[:, j]
    return validate_proba(oof)


class _ClassifierWrapper(ClassifierMixin, BaseEstimator):
    """Shared fit/predict plumbing for classification wrappers."""

    def _fit_base(self, X, y):
        matrix, names = _as_numeric_matrix(X)
        codes, classes = encode_labels(y)
        if len(codes) != matrix.shape[0]:
            raise ValueError("X and y length mismatch")
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = matrix.shape[1]
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return matrix, codes

    def _query_matrix(self, X):
        matrix, names = _as_numeric_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {matrix.shape[1]} features, fit saw "
                f"{self.n_features_in_}")
        return matrix

    def predict(self, X):
        proba = self.predict_proba(X)
        if getattr(self, "cost_matrix", None) is not None:
            codes = expected_cost_predict(proba, self.cost_matrix)
        elif self.n_classes_ == 2:
            codes = (proba[:, 1]
                     >= getattr(self, "threshold", 0.5)).astype(int)
        else:
            codes = np.argmax(proba, axis=1)
        return self.classes_[codes]

    def predict_topk(self, X, k=3):
        proba = self.predict_proba(X)
        k = min(int(k), self.n_classes_)
        order = np.argsort(-proba, axis=1)[:, :k]
        return (self.classes_[order],
                np.take_along_axis(proba, order, axis=1))

    def use(self, X, y):
        """Alias of fit(), matching the pretrained-model verb."""
        return self.fit(X, y)


def _default_base(backend):
    return KogumoClassifier(backend=backend or StubClassifierBackend())


class CalibratedClassifier(_ClassifierWrapper):
    """Base classifier plus probability calibration fit on OOF probs.

    The calibrator (``method="auto"`` by default, see
    ``fit_calibrator``) is fit on out-of-fold probabilities from
    clones of the base estimator; the base is then refit on all
    rows. Calibration fixes probability levels, not ranking: AUC is
    unchanged by temperature/Platt/isotonic, log loss and Brier are
    the point.
    """

    def __init__(self, estimator=None, method="auto", cv=5,
                 random_state=0, threshold=0.5, cost_matrix=None):
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.random_state = random_state
        self.threshold = threshold
        self.cost_matrix = cost_matrix

    def fit(self, X, y):
        matrix, codes = self._fit_base(X, y)
        base = self.estimator if self.estimator is not None \
            else _default_base(None)
        oof = _oof_proba(base, matrix, codes, self.cv,
                         self.random_state)
        self.oof_proba_ = oof
        self.calibrator_ = fit_calibrator(
            codes, oof, method=self.method,
            random_state=self.random_state)
        # Honest calibrated OOF: calibrators refit per fold, so the
        # calibrated metrics are not scored on their own fit rows.
        calibrated_oof = np.zeros_like(oof)
        splitter = StratifiedKFold(
            n_splits=min(self.cv, int(np.min(np.bincount(codes)))),
            shuffle=True, random_state=self.random_state)
        for train_idx, test_idx in splitter.split(oof, codes):
            fold_cal = fit_calibrator(
                codes[train_idx], oof[train_idx],
                method=self.calibrator_.method,
                random_state=self.random_state)
            calibrated_oof[test_idx] = fold_cal.transform(oof[test_idx])
        self.calibrated_oof_proba_ = calibrated_oof
        self.oof_metrics_ = {
            "raw": classification_metrics(codes, oof),
            "calibrated": classification_metrics(codes, calibrated_oof),
        }
        self.estimator_ = clone(base).fit(matrix, codes)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        matrix = self._query_matrix(X)
        return self.calibrator_.transform(
            self.estimator_.predict_proba(matrix))


class LogOddsBoostingClassifier(_ClassifierWrapper):
    """Gated log-odds residual boosting on top of a base classifier.

    Binary: one logistic hgb.cpp booster fits the correction to the
    base log-odds (gradient p - y, hessian p(1-p), base log-odds as
    offset). Multiclass: one booster per class, one-vs-rest, and the
    corrected log-probabilities are renormalized by softmax. That
    OvR design is stated plainly: it is not a joint softmax booster,
    and corrections can fight across classes, which is why the gate
    exists.

    The gate is out-of-fold log loss: boosters are fit on OOF base
    probabilities, shrinkage is chosen on the same OOF rows over a
    grid, and if no shrinkage beats the base, ``gate_`` refuses and
    prediction is the base alone. ``residual="self"`` boosts with a
    clone of the base classifier instead of trees: the clone is fit
    on the same context and its log-probabilities are the correction
    direction. Measured on regression, tree correctors captured
    about six times the self-boost gain; expect the same ordering
    here and let the gate decide.
    """

    def __init__(self, estimator=None, residual="hgb", cv=5,
                 shrinkage="auto", max_iter=200, learning_rate=0.06,
                 max_leaf_nodes=31, class_weight=None,
                 random_state=0, threshold=0.5, cost_matrix=None):
        self.estimator = estimator
        self.residual = residual
        self.cv = cv
        self.shrinkage = shrinkage
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.class_weight = class_weight
        self.random_state = random_state
        self.threshold = threshold
        self.cost_matrix = cost_matrix

    def _fit_correctors(self, matrix, codes, base_proba):
        """Return list of per-class corrector callables X -> delta."""
        k = base_proba.shape[1]
        log_p = np.log(np.clip(base_proba, _EPS, 1.0))
        weights = None
        if self.class_weight is not None:
            per_class = class_weights(codes, mode=self.class_weight)
            weights = per_class[codes]
        correctors = []
        if self.residual == "hgb":
            classes_to_fit = [1] if k == 2 else list(range(k))
            for cls in classes_to_fit:
                binary = (codes == cls).astype(int)
                if k == 2:
                    offset = log_p[:, 1] - log_p[:, 0]
                else:
                    offset = log_p[:, cls]
                booster = HGBClassifier(
                    max_iter=self.max_iter,
                    learning_rate=self.learning_rate,
                    max_leaf_nodes=self.max_leaf_nodes,
                    random_state=self.random_state)
                booster.fit(matrix, binary, sample_weight=weights,
                            init_offset=offset)
                correctors.append((cls, booster))
        elif self.residual == "self":
            # Direction: a fresh clone's log-probabilities. Fit on the
            # same rows the OOF base saw as context in aggregate;
            # shrinkage/gate on OOF log loss keeps it honest-ish, and
            # the docstring states the limitation.
            base = self.estimator if self.estimator is not None \
                else _default_base(None)
            clone_fit = clone(base).fit(matrix, codes)
            correctors.append(("self", clone_fit))
        else:
            raise ValueError(
                f"residual must be 'hgb' or 'self', got {self.residual!r}")
        return correctors

    def _correction(self, correctors, matrix, base_proba):
        k = base_proba.shape[1]
        log_p = np.log(np.clip(base_proba, _EPS, 1.0))
        delta = np.zeros_like(log_p)
        for cls, corrector in correctors:
            if cls == "self":
                self_p = corrector.predict_proba(matrix)
                delta = np.log(np.clip(self_p, _EPS, 1.0)) - log_p
            elif k == 2:
                delta[:, 1] = corrector.decision_function(matrix)
                delta[:, 0] = -delta[:, 1]
            else:
                delta[:, cls] = corrector.decision_function(matrix)
        return delta

    def fit(self, X, y):
        matrix, codes = self._fit_base(X, y)
        base = self.estimator if self.estimator is not None \
            else _default_base(None)
        oof = _oof_proba(base, matrix, codes, self.cv,
                         self.random_state)
        self.oof_proba_ = oof
        # Cross-fit the correctors: delta on each fold comes from
        # correctors fit on the other folds, so the gate and
        # shrinkage are not scored on rows the trees memorized.
        delta = np.zeros_like(oof)
        splitter = StratifiedKFold(
            n_splits=min(self.cv, int(np.min(np.bincount(codes)))),
            shuffle=True, random_state=self.random_state)
        for train_idx, test_idx in splitter.split(matrix, codes):
            fold_correctors = self._fit_correctors(
                matrix[train_idx], codes[train_idx], oof[train_idx])
            delta[test_idx] = self._correction(
                fold_correctors, matrix[test_idx], oof[test_idx])
        correctors = self._fit_correctors(matrix, codes, oof)
        log_p = np.log(np.clip(oof, _EPS, 1.0))
        base_loss = log_loss(codes, oof)
        if self.shrinkage == "auto":
            grid = np.concatenate([[0.0], np.linspace(0.05, 1.0, 20)])
        else:
            grid = np.array([0.0, float(self.shrinkage)])
        losses = [log_loss(codes, softmax(log_p + s * delta))
                  for s in grid]
        best = int(np.argmin(losses))
        self.shrinkage_ = float(grid[best])
        self.gate_ = {
            "boost": bool(self.shrinkage_ > 0
                          and losses[best] < base_loss),
            "base_oof_log_loss": float(base_loss),
            "boosted_oof_log_loss": float(losses[best]),
            "shrinkage": self.shrinkage_,
            "reason": ("OOF log loss improves"
                       if self.shrinkage_ > 0
                       and losses[best] < base_loss else
                       "no shrinkage beats base OOF log loss; refusing"),
        }
        if not self.gate_["boost"]:
            self.shrinkage_ = 0.0
        self.estimator_ = clone(base).fit(matrix, codes)
        # Final correctors are fit on all OOF base probabilities;
        # gate/shrinkage above came from cross-fitted deltas.
        self.correctors_ = correctors
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        matrix = self._query_matrix(X)
        base_proba = validate_proba(
            self.estimator_.predict_proba(matrix), self.n_classes_)
        if self.shrinkage_ == 0.0:
            return base_proba
        delta = self._correction(self.correctors_, matrix, base_proba)
        log_p = np.log(np.clip(base_proba, _EPS, 1.0))
        return softmax(log_p + self.shrinkage_ * delta)


class CaruanaClassifier(_ClassifierWrapper):
    """Caruana greedy ensemble selection on OOF probabilities.

    Candidates are estimators with ``predict_proba``; selection
    greedily adds the candidate (with replacement) whose inclusion
    most improves OOF log loss (or macro OvR AUC with
    ``metric="auc"``). Weights are pick shares. Selection is only as
    honest as the folds: stratified for iid tables, blocked custom
    folds for temporal data via ``cv`` as an iterable of
    (train, test) index pairs.
    """

    def __init__(self, estimators, cv=5, max_picks=30, tol=1e-4,
                 metric="logloss", random_state=0, threshold=0.5,
                 cost_matrix=None):
        self.estimators = estimators
        self.cv = cv
        self.max_picks = max_picks
        self.tol = tol
        self.metric = metric
        self.random_state = random_state
        self.threshold = threshold
        self.cost_matrix = cost_matrix

    def _named(self):
        if isinstance(self.estimators, dict):
            return list(self.estimators.items())
        named = []
        for i, est in enumerate(self.estimators):
            if isinstance(est, tuple) and len(est) == 2:
                named.append(est)
            else:
                named.append((f"cand_{i}", est))
        return named

    def fit(self, X, y):
        matrix, codes = self._fit_base(X, y)
        named = self._named()
        if not named:
            raise ValueError("estimators must be non-empty")
        oofs = []
        for name, est in named:
            oofs.append(_oof_proba(est, matrix, codes, self.cv,
                                   self.random_state))
        self.oof_proba_ = {name: oof for (name, _), oof
                           in zip(named, oofs)}

        def score(proba):
            if self.metric == "logloss":
                return -log_loss(codes, proba)
            if self.metric == "auc":
                return auc_ovr(codes, proba)
            raise ValueError(
                f"metric must be logloss/auc, got {self.metric!r}")

        counts = np.zeros(len(named), dtype=int)
        picks = []
        current = np.zeros_like(oofs[0])
        current_score = -np.inf
        for step in range(1, int(self.max_picks) + 1):
            scores = [score((current * (step - 1) + oof) / step)
                      for oof in oofs]
            best = int(np.argmax(scores))
            if step > 1 and scores[best] <= current_score + self.tol:
                break
            counts[best] += 1
            picks.append(named[best][0])
            current = (current * (step - 1) + oofs[best]) / step
            current_score = scores[best]
        self.counts_ = {name: int(c) for (name, _), c
                        in zip(named, counts)}
        self.weights_ = {name: float(c / counts.sum())
                         for (name, _), c in zip(named, counts)}
        self.picks_ = picks
        self.oof_score_ = float(current_score)
        self.estimators_ = [
            (name, clone(est).fit(matrix, codes))
            for (name, est), c in zip(named, counts) if c > 0]
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        matrix = self._query_matrix(X)
        proba = np.zeros((len(matrix), self.n_classes_))
        for name, est in self.estimators_:
            proba += self.weights_[name] * validate_proba(
                est.predict_proba(matrix), self.n_classes_)
        return validate_proba(proba)


class ConformalClassifier(_ClassifierWrapper):
    """Conformal prediction sets (APS/RAPS) around a base classifier.

    Calibration scores come from OOF probabilities; the base is
    refit on all rows. ``predict_sets`` returns boolean [n, K]
    membership, ``predict_set_labels`` lists of labels. Coverage is
    marginal at 1 - alpha under exchangeability, not conditional on
    class or regime; check per-class coverage before trusting sets
    for a rare class.
    """

    def __init__(self, estimator=None, alpha=0.1, method="raps",
                 k_reg=1, lam=0.01, cv=5, random_state=0):
        self.estimator = estimator
        self.alpha = alpha
        self.method = method
        self.k_reg = k_reg
        self.lam = lam
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        matrix, codes = self._fit_base(X, y)
        base = self.estimator if self.estimator is not None \
            else _default_base(None)
        oof = _oof_proba(base, matrix, codes, self.cv,
                         self.random_state)
        self.oof_proba_ = oof
        scores = conformal_scores(codes, oof, method=self.method,
                                  k_reg=self.k_reg, lam=self.lam)
        self.quantile_ = conformal_quantile(scores, alpha=self.alpha)
        cal_sets = conformal_sets(oof, self.quantile_,
                                  method=self.method,
                                  k_reg=self.k_reg, lam=self.lam)
        self.calibration_coverage_ = float(np.mean(
            cal_sets[np.arange(len(codes)), codes]))
        self.calibration_set_size_ = float(cal_sets.sum(axis=1).mean())
        self.estimator_ = clone(base).fit(matrix, codes)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        return validate_proba(
            self.estimator_.predict_proba(self._query_matrix(X)),
            self.n_classes_)

    def predict_sets(self, X):
        return conformal_sets(self.predict_proba(X), self.quantile_,
                              method=self.method, k_reg=self.k_reg,
                              lam=self.lam)

    def predict_set_labels(self, X):
        sets = self.predict_sets(X)
        return [self.classes_[row].tolist() for row in sets]


# -- fine-tuning, distillation, stage-3 diet (cross-entropy) -------------
#
# These operate on a NanoKumoClassifier (local checkpoint weights,
# random-init for wiring tests) through the model's own inference
# recipe with one estimator, exactly like regression fine-tuning.
# Loss is cross-entropy on log-probabilities; distillation adds a
# temperature-scaled KL term toward teacher probabilities;
# checkpoint selection is held-out log loss, never accuracy.


def _resolve_torch_classifier(model):
    from kogumo.model import NanoKumoClassifier

    if isinstance(model, NanoKumoClassifier):
        return model
    backend = getattr(model, "backend_", None)
    if isinstance(backend, _CheckpointBackend):
        return backend._load()
    raise TypeError(
        "expected a NanoKumoClassifier or a fitted KogumoClassifier "
        "with a checkpoint backend; stub/callable backends have no "
        "weights to fine-tune. Use tier='nano' (published "
        "checkpoint) or pass a local checkpoint.")


def _cls_tables(X, codes, names, device):
    import sdm

    x_table = sdm.TableTensor.from_pandas(
        pd.DataFrame(X, columns=names),
        stypes={c: "numerical" for c in names}, device=device)
    y_table = None
    if codes is not None:
        y_table = sdm.TableTensor.from_pandas(
            pd.DataFrame({"target": pd.Categorical(codes)}),
            stypes={"target": "categorical"}, device=device)
    return x_table, y_table


def _cls_forward(model, X_ctx, codes_ctx, X_q, names, device, gen):
    x_ctx, y_ctx = _cls_tables(X_ctx, codes_ctx, names, device)
    x_q, _ = _cls_tables(X_q, None, names, device)
    out = model(x_context=x_ctx, y_context=y_ctx, x_query=x_q,
                num_estimators=1, generator=gen)
    return _reorder_class_columns(out, int(np.max(codes_ctx)) + 1)


def _stratified_split(codes, val_frac, rng):
    val_idx, train_idx = [], []
    for cls in np.unique(codes):
        idx = np.where(codes == cls)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(val_frac * len(idx))))
        if len(idx) - n_val < 2:
            n_val = max(0, len(idx) - 2)
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.array(train_idx), np.array(val_idx)


def _episode_indices(codes, context_size, query_size, rng):
    """Context/query indices with every class in context."""
    classes = np.unique(codes)
    context = []
    per_class = max(1, context_size // len(classes))
    for cls in classes:
        idx = np.where(codes == cls)[0]
        context.extend(rng.choice(
            idx, size=min(per_class, len(idx)),
            replace=False).tolist())
    remaining = np.setdiff1d(np.arange(len(codes)), context)
    if len(context) < context_size and len(remaining):
        extra = rng.choice(
            remaining,
            size=min(context_size - len(context), len(remaining)),
            replace=False)
        context.extend(extra.tolist())
        remaining = np.setdiff1d(np.arange(len(codes)), context)
    if len(remaining) >= query_size:
        query = rng.choice(remaining, size=query_size, replace=False)
    else:
        query = rng.choice(np.arange(len(codes)), size=query_size,
                           replace=True)
    rng.shuffle(context)
    return np.array(context), np.array(query)


def finetune_classifier(model, X, y, *, epochs=25, iters_per_epoch=10,
                        lr=1e-5, context_size=512, query_size=128,
                        val_frac=0.2, freeze="none", class_weight=None,
                        teacher=None, distill_alpha=1.0,
                        temperature=2.0, seed=0, weight_decay=0.0):
    """Fine-tune a classification checkpoint on one labeled table.

    Cross-entropy loss, held-out log-loss checkpoint selection
    (best weights restored), optional class weights, optional
    teacher distillation: ``teacher`` is a NanoKumoClassifier or a
    callable ``X -> proba``; the loss adds ``distill_alpha`` times
    temperature-scaled KL(teacher || student). ``freeze`` is
    "none", "head", or "icl", as in regression fine-tuning.

    Dose guidance transfers from regression only as a starting
    point: lr=1e-5 single-table, validate on held-out log loss, and
    compare against the frozen checkpoint before trusting it.
    Returns ``(model, history)``.
    """
    import torch
    import torch.nn.functional as F

    net_model = _resolve_torch_classifier(model)
    matrix, names = _as_numeric_matrix(X)
    if names is None:
        names = [f"x{i}" for i in range(matrix.shape[1])]
    codes, classes = encode_labels(y)
    device = next(net_model.parameters()).device
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    train_idx, val_idx = _stratified_split(codes, val_frac, rng)
    if len(val_idx) == 0 or len(train_idx) < 4:
        raise ValueError("not enough rows per class for a val split")

    weights = None
    if class_weight is not None:
        weights = torch.as_tensor(
            class_weights(codes, mode=class_weight),
            dtype=torch.float32, device=device)

    backbone = net_model.models["classification"]
    if freeze == "none":
        params = list(net_model.parameters())
    elif freeze == "head":
        params = list(backbone.icl_block.head.parameters())
        if backbone.icl_block.y_lin is not None:
            params += list(backbone.icl_block.y_lin.parameters())
    elif freeze == "icl":
        params = list(backbone.icl_block.parameters())
    else:
        raise ValueError(f"freeze must be none/head/icl, got {freeze!r}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def evaluate():
        net_model.eval()
        ctx_idx, _ = _episode_indices(
            codes[train_idx], min(context_size, len(train_idx)),
            1, np.random.default_rng(seed + 999983))
        with torch.inference_mode():
            proba = _cls_forward(
                net_model, matrix[train_idx][ctx_idx],
                codes[train_idx][ctx_idx], matrix[val_idx],
                names, device, gen).cpu().numpy()
        return log_loss(codes[val_idx], validate_proba(
            proba, len(classes)))

    history = {"val_log_loss": [evaluate()], "best_val_log_loss": None}
    best = history["val_log_loss"][0]
    best_state = {k: v.detach().cpu().clone()
                  for k, v in net_model.state_dict().items()}
    for _epoch in range(int(epochs)):
        net_model.train()
        for _it in range(int(iters_per_epoch)):
            ctx_rel, qry_rel = _episode_indices(
                codes[train_idx],
                min(context_size, len(train_idx)),
                min(query_size, len(train_idx)), rng)
            ctx_idx, qry_idx = train_idx[ctx_rel], train_idx[qry_rel]
            proba = _cls_forward(net_model, matrix[ctx_idx],
                                 codes[ctx_idx], matrix[qry_idx],
                                 names, device, gen)
            log_p = torch.log(torch.clamp(proba, _EPS, 1.0))
            loss = F.nll_loss(log_p, torch.as_tensor(
                codes[qry_idx], device=device), weight=weights)
            if teacher is not None:
                if callable(teacher) and not hasattr(teacher, "models"):
                    teacher_p = validate_proba(
                        teacher(matrix[qry_idx]), len(classes))
                    teacher_t = torch.as_tensor(
                        teacher_p, dtype=torch.float32, device=device)
                else:
                    teacher_model = _resolve_torch_classifier(teacher)
                    with torch.no_grad():
                        teacher_t = _cls_forward(
                            teacher_model, matrix[ctx_idx],
                            codes[ctx_idx], matrix[qry_idx],
                            names, device, gen)
                soft_teacher = torch.softmax(
                    torch.log(torch.clamp(teacher_t, _EPS, 1.0))
                    / temperature, dim=-1)
                soft_student = torch.log_softmax(
                    log_p / temperature, dim=-1)
                loss = loss + distill_alpha * temperature ** 2 * \
                    F.kl_div(soft_student, soft_teacher,
                             reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_model.parameters(), 1.0)
            opt.step()
        value = evaluate()
        history["val_log_loss"].append(value)
        if value < best:
            best = value
            best_state = {k: v.detach().cpu().clone()
                          for k, v in net_model.state_dict().items()}
    net_model.load_state_dict(
        {k: v.to(device) for k, v in best_state.items()})
    net_model.eval()
    history["best_val_log_loss"] = float(best)
    history["classes"] = classes.tolist()
    return model, history


def diet_classifier(model, tables, *, target="target",
                    validation_tables=None, static_cols=None,
                    lr=1e-4, steps=450, context_size=1024,
                    query_size=256, donor_frac=0.5,
                    val_table_frac=0.2, eval_every=50, seed=0,
                    n_seeds=1, class_weight=None, weight_decay=0.0):
    """Stage-3 diet training for classification: many related tables.

    Same design as regression ``diet_train``: mixed donor context
    (half target table, half donor blocks by default, so static
    per-table specs vary inside the context), whole tables held out
    for validation, checkpoint selection on held-out-table log loss,
    optional multi-seed weight soup. Defaults carry the regression
    strong-dose recipe (lr=1e-4, 450 steps); that dose is validated
    for regression, not yet for classification, so validate lr on
    held-out tables before trusting a classification diet.

    Tables are DataFrames with the ``target`` label column or
    ``(X, y)`` tuples, sharing a schema and a label set of at most
    10 classes. Returns ``(model, history)``.
    """
    import copy

    import torch
    import torch.nn.functional as F

    from kogumo.diet import _episode, _normalize_tables

    net_model = _resolve_torch_classifier(model)
    if static_cols and donor_frac == 0:
        raise ValueError(
            "static_cols need donor context; keep donor_frac > 0")

    # Normalize with labels kept as codes: reuse the regression
    # table normalizer on a numeric copy, then map labels to codes.
    def normalize(raw_tables):
        normalized, names = _normalize_tables(
            [(t[0] if isinstance(t, tuple)
              else t.drop(columns=[target]),
              np.zeros(len(t[1] if isinstance(t, tuple) else t)))
             for t in raw_tables], target)
        labels = []
        for t in raw_tables:
            if isinstance(t, tuple):
                labels.append(np.asarray(t[1]).ravel())
            else:
                labels.append(t[target].to_numpy().ravel())
        return normalized, names, labels

    train_norm, names, train_labels = normalize(list(tables))
    all_labels = np.concatenate(train_labels)
    _, classes = encode_labels(all_labels)
    train_tables = [
        (matrix, encode_labels(labels, classes=classes)[0]
         .astype(np.float64))
        for (matrix, _), labels in zip(train_norm, train_labels)]
    if validation_tables is not None:
        val_norm, val_names, val_labels = normalize(
            list(validation_tables))
        if val_names != names:
            raise ValueError("validation tables must share the schema")
        val_tables = [
            (matrix, encode_labels(labels, classes=classes)[0]
             .astype(np.float64))
            for (matrix, _), labels in zip(val_norm, val_labels)]
    else:
        if len(train_tables) < 3:
            raise ValueError(
                "splitting validation by table needs >= 3 tables")
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(train_tables))
        n_val = min(len(train_tables) - 2,
                    max(1, int(round(val_table_frac
                                     * len(train_tables)))))
        val_idx = set(order[:n_val].tolist())
        val_tables = [train_tables[i] for i in sorted(val_idx)]
        train_tables = [t for i, t in enumerate(train_tables)
                        if i not in val_idx]
    if static_cols:
        unknown = [c for c in static_cols if c not in names]
        if unknown:
            raise ValueError(f"static_cols not in schema: {unknown}")

    device = next(net_model.parameters()).device
    weights = None
    if class_weight is not None:
        pooled = np.concatenate([t[1] for t in train_tables]).astype(int)
        weights = torch.as_tensor(
            class_weights(pooled, mode=class_weight),
            dtype=torch.float32, device=device)

    val_rng = np.random.default_rng(seed + 7919)
    val_episodes = [
        _episode(val_rng, train_tables, table,
                 context_size=context_size, query_size=query_size,
                 donor_frac=donor_frac, temporal=False,
                 donor_pool=train_tables)
        for table in val_tables]

    def validation_log_loss(active_model):
        active_model.eval()
        gen = torch.Generator(device=device).manual_seed(seed + 999983)
        losses = []
        with torch.inference_mode():
            for x_ctx, y_ctx, x_q, y_q, _scale in val_episodes:
                proba = _cls_forward(
                    active_model, x_ctx, y_ctx.astype(int), x_q,
                    names, device, gen).cpu().numpy()
                losses.append(log_loss(
                    y_q.astype(int),
                    validate_proba(proba, len(classes))))
        return float(np.mean(losses))

    def train_one(active_model, run_seed):
        rng = np.random.default_rng(run_seed)
        gen = torch.Generator(device=device).manual_seed(run_seed)
        opt = torch.optim.AdamW(active_model.parameters(), lr=lr,
                                weight_decay=weight_decay)
        val_steps, val_losses = [0], [validation_log_loss(active_model)]
        best, best_step = val_losses[0], 0
        best_state = {k: v.detach().cpu().clone()
                      for k, v in active_model.state_dict().items()}
        for step in range(1, int(steps) + 1):
            active_model.train()
            table = train_tables[int(rng.integers(0, len(train_tables)))]
            x_ctx, y_ctx, x_q, y_q, _scale = _episode(
                rng, train_tables, table, context_size=context_size,
                query_size=query_size, donor_frac=donor_frac,
                temporal=False)
            proba = _cls_forward(active_model, x_ctx,
                                 y_ctx.astype(int), x_q, names,
                                 device, gen)
            loss = F.nll_loss(
                torch.log(torch.clamp(proba, _EPS, 1.0)),
                torch.as_tensor(y_q.astype(int), device=device),
                weight=weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                active_model.parameters(), 1.0)
            opt.step()
            if step % eval_every == 0 or step == steps:
                value = validation_log_loss(active_model)
                val_steps.append(step)
                val_losses.append(value)
                if value < best:
                    best, best_step = value, step
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in active_model.state_dict().items()}
        active_model.load_state_dict(
            {k: v.to(device) for k, v in best_state.items()})
        active_model.eval()
        return {"val_steps": val_steps, "val_log_loss": val_losses,
                "best_val_log_loss": float(best),
                "best_step": int(best_step), "seed": int(run_seed)}

    seed_histories = []
    if n_seeds == 1:
        history = train_one(net_model, seed)
        seed_histories.append(history)
        soup_val = None
    else:
        states = []
        for s in range(int(n_seeds)):
            member = copy.deepcopy(net_model)
            seed_histories.append(train_one(member, seed + s))
            states.append({k: v.detach().cpu().clone()
                           for k, v in member.state_dict().items()})
            del member
        soup = {}
        for key in states[0]:
            if states[0][key].is_floating_point():
                soup[key] = torch.stack(
                    [st[key].float() for st in states]).mean(0).to(
                        states[0][key].dtype)
            else:
                soup[key] = states[0][key]
        net_model.load_state_dict(
            {k: v.to(device) for k, v in soup.items()})
        net_model.eval()
        soup_val = validation_log_loss(net_model)
        history = seed_histories[0]
    result = {
        "val_steps": history["val_steps"],
        "val_log_loss": history["val_log_loss"],
        "best_val_log_loss": history["best_val_log_loss"],
        "best_step": history["best_step"],
        "initial_val_log_loss": history["val_log_loss"][0],
        "seed_histories": seed_histories,
        "soup_val_log_loss": soup_val,
        "classes": classes.tolist(),
        "config": {"lr": lr, "steps": steps,
                   "context_size": context_size,
                   "query_size": query_size, "donor_frac": donor_frac,
                   "seed": seed, "n_seeds": n_seeds,
                   "n_train_tables": len(train_tables),
                   "n_validation_tables": len(val_tables),
                   "feature_names": names},
    }
    return model, result


# -- explainability --------------------------------------------------------


def permutation_importance_classifier(estimator, X, y, n_repeats=5,
                                      random_state=0):
    """Permutation importance by log-loss increase, per feature.

    Importance is not causal and correlated features share credit;
    the frame reports mean and sd across repeats so noise is visible.
    """
    matrix, names = _as_numeric_matrix(X)
    if names is None:
        names = [f"x{i}" for i in range(matrix.shape[1])]
    codes, _ = encode_labels(y)
    base = log_loss(codes, estimator.predict_proba(matrix))
    rng = np.random.default_rng(random_state)
    rows = []
    for j, name in enumerate(names):
        increases = []
        for _ in range(int(n_repeats)):
            shuffled = matrix.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            increases.append(
                log_loss(codes, estimator.predict_proba(shuffled))
                - base)
        rows.append({"feature": name,
                     "log_loss_increase": float(np.mean(increases)),
                     "log_loss_increase_std": float(np.std(increases)),
                     "base_log_loss": float(base)})
    return pd.DataFrame(rows).sort_values(
        "log_loss_increase", ascending=False).reset_index(drop=True)


def partial_dependence_classifier(estimator, X, feature, grid_size=20):
    """PDP of class probabilities over one feature's grid.

    Returns a long DataFrame: feature value, class, mean predicted
    probability. Classes are the estimator's ``classes_`` when
    available, else integer codes.
    """
    matrix, names = _as_numeric_matrix(X)
    if names is None:
        names = [f"x{i}" for i in range(matrix.shape[1])]
    if isinstance(feature, str):
        if feature not in names:
            raise ValueError(f"feature {feature!r} not in {names}")
        j = names.index(feature)
    else:
        j = int(feature)
        feature = names[j]
    values = matrix[:, j]
    finite = values[np.isfinite(values)]
    grid = np.unique(np.quantile(
        finite, np.linspace(0.02, 0.98, int(grid_size))))
    classes = getattr(estimator, "classes_", None)
    rows = []
    for value in grid:
        modified = matrix.copy()
        modified[:, j] = value
        proba = estimator.predict_proba(modified)
        if classes is None:
            classes = np.arange(proba.shape[1])
        for k in range(proba.shape[1]):
            rows.append({"feature": feature, "value": float(value),
                         "class": classes[k],
                         "mean_probability": float(proba[:, k].mean())})
    return pd.DataFrame(rows)
