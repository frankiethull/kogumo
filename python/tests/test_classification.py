# SPDX-License-Identifier: Apache-2.0
"""Classification helper tests: synthetic binary/multiclass.

StubClassifierBackend exercises the whole helper surface offline.
Real nano and atto checkpoint tests run only when
KOGUMO_CLS_NANO_WEIGHTS / KOGUMO_CLS_ATTO_WEIGHTS point at cached
local model.safetensors files, so CI never downloads.
"""
import os

import numpy as np
import pandas as pd
import pytest

from kogumo import (
    CalibratedClassifier, CaruanaClassifier, ConformalClassifier,
    HGBClassifier, KogumoClassifier, LogOddsBoostingClassifier,
    HF_CLASSIFICATION_REPOS, HF_CLASSIFICATION_REVISIONS,
    PUBLISHED_CLS_TIERS, StubClassifierBackend, auc_ovr,
    balanced_context_indices,
    class_weights, classification_metrics, conformal_quantile,
    conformal_scores, conformal_sets, decision_curve,
    expected_cost_predict, fit_calibrator, log_loss, prior_correction,
    reliability_table, threshold_tune,
)
from kogumo.classification import (
    diet_classifier, finetune_classifier,
    partial_dependence_classifier, permutation_importance_classifier,
)


def make(n=900, k=3, seed=0, d=5):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.0, size=(k, d))
    y = rng.integers(0, k, n)
    X = centers[y] + rng.normal(size=(n, d))
    return X, y, centers


def stub():
    return KogumoClassifier(backend=StubClassifierBackend())


@pytest.mark.parametrize("k", [2, 3, 10])
def test_classifier_shapes(k):
    X, y, _ = make(k=k, seed=k)
    model = stub().use(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), k)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert model.classes_.tolist() == list(range(k))
    labels, probs = model.predict_topk(X, k=2)
    assert labels.shape == (len(y), 2)
    assert np.all(probs[:, 0] >= probs[:, 1])
    assert set(np.unique(model.predict(X))).issubset(set(range(k)))


def test_classifier_string_labels_and_threshold():
    X, y, _ = make(k=2, seed=2)
    labels = np.where(y == 1, "yes", "no")
    model = KogumoClassifier(backend=StubClassifierBackend(),
                             threshold=0.9).fit(X, labels)
    assert model.classes_.tolist() == ["no", "yes"]
    assert set(np.unique(model.predict(X))).issubset({"no", "yes"})


def test_classifier_rejects_too_many_classes():
    X = np.random.default_rng(0).normal(size=(110, 3))
    y = np.arange(110) % 11
    with pytest.raises(ValueError, match="2 to 10"):
        stub().fit(X, y)


def test_classification_hf_repos_and_published_tiers():
    assert HF_CLASSIFICATION_REPOS == {
        "nano": "Nanite-Labs/nanites-kogumo-nano-tabular-classification",
        "atto": "Nanite-Labs/nanites-kogumo-atto-tabular-classification",
    }
    assert PUBLISHED_CLS_TIERS == ("nano", "atto")
    assert HF_CLASSIFICATION_REVISIONS == {
        "nano": "f1d69d8a2162b9ded55a21c81706a005ace433a4",
        "atto": "fad75b175cde7a69b2775533055605abf9f3d50d",
    }


def test_classifier_rejects_non_classification_tier():
    X, y, _ = make(n=100, k=2)
    with pytest.raises(ValueError, match="classification tiers are"):
        KogumoClassifier(tier="micro").fit(X, y)


@pytest.mark.parametrize("tier", ["nano", "atto"])
def test_classifier_default_resolves_published_backend(tier):
    # Resolution only: no download until predict loads the backend.
    X, y, _ = make(n=100, k=2)
    model = KogumoClassifier(tier=tier).fit(X, y)
    assert model.backend_.tier == tier
    assert model.backend_.checkpoint is None


@pytest.mark.skipif(
    not os.environ.get("KOGUMO_CLS_NANO_WEIGHTS"),
    reason="set KOGUMO_CLS_NANO_WEIGHTS to cached nano safetensors")
@pytest.mark.parametrize("k", [2, 5, 10])
def test_real_nano_checkpoint_binary_multiclass(k):
    # Cached local file only; never downloads in tests. Guards the
    # sdm output-column permutation: probabilities must come back
    # in class-code order, not recipe-shuffled order.
    rng = np.random.default_rng(1)
    centers = rng.normal(scale=3, size=(k, 6))
    y = np.tile(np.arange(k), 60)
    rng.shuffle(y)
    X = centers[y] + rng.normal(scale=0.5, size=(len(y), 6))
    n = k * 40
    model = KogumoClassifier(
        checkpoint=os.environ["KOGUMO_CLS_NANO_WEIGHTS"],
        num_estimators=4, random_state=0).use(X[:n], y[:n])
    proba = model.predict_proba(X[n:])
    assert proba.shape == (len(y) - n, k)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (model.predict(X[n:]) == y[n:]).mean() > 0.95
    assert classification_metrics(y[n:], proba)["log_loss"] < 0.05


@pytest.mark.skipif(
    not os.environ.get("KOGUMO_CLS_ATTO_WEIGHTS"),
    reason="set KOGUMO_CLS_ATTO_WEIGHTS to cached atto safetensors")
@pytest.mark.parametrize("k", [2, 5, 10])
def test_real_atto_checkpoint_binary_multiclass(k):
    # Cached local file only; never downloads in tests. Same
    # column-order guard as nano: probabilities in class-code
    # order, not recipe-shuffled order.
    rng = np.random.default_rng(1)
    centers = rng.normal(scale=3, size=(k, 6))
    y = np.tile(np.arange(k), 60)
    rng.shuffle(y)
    X = centers[y] + rng.normal(scale=0.5, size=(len(y), 6))
    n = k * 40
    model = KogumoClassifier(
        tier="atto",
        checkpoint=os.environ["KOGUMO_CLS_ATTO_WEIGHTS"],
        num_estimators=4, random_state=0).use(X[:n], y[:n])
    proba = model.predict_proba(X[n:])
    assert proba.shape == (len(y) - n, k)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (model.predict(X[n:]) == y[n:]).mean() > 0.95
    assert classification_metrics(y[n:], proba)["log_loss"] < 0.05


@pytest.mark.skipif(
    not os.environ.get("KOGUMO_CLS_ATTO_WEIGHTS"),
    reason="set KOGUMO_CLS_ATTO_WEIGHTS to cached atto safetensors")
def test_real_atto_default_download_wiring_offline(monkeypatch):
    # Default atto load resolves the pinned repo/revision and reads
    # the seeded cache file; the hub call is stubbed, no fetch.
    import huggingface_hub

    seen = {}

    def fake_download(**kwargs):
        seen.update(kwargs)
        return os.environ["KOGUMO_CLS_ATTO_WEIGHTS"]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        fake_download)
    X, y, _ = make(n=200, k=2, seed=2)
    model = KogumoClassifier(tier="atto", num_estimators=2,
                             random_state=0).use(X, y)
    proba = model.predict_proba(X[:20])
    assert proba.shape == (20, 2)
    assert seen["repo_id"] == \
        "Nanite-Labs/nanites-kogumo-atto-tabular-classification"
    assert seen["revision"] == \
        "fad75b175cde7a69b2775533055605abf9f3d50d"
    assert seen["filename"] == "model.safetensors"


@pytest.mark.skipif(
    not os.environ.get("KOGUMO_CLS_ATTO_WEIGHTS"),
    reason="set KOGUMO_CLS_ATTO_WEIGHTS to cached atto safetensors")
def test_real_atto_helpers_calibration_conformal_boosting():
    X, y, _ = make(n=450, k=3, seed=1)
    base = KogumoClassifier(
        tier="atto",
        checkpoint=os.environ["KOGUMO_CLS_ATTO_WEIGHTS"],
        num_estimators=2, random_state=0)
    calibrated = CalibratedClassifier(base, cv=3).fit(X, y)
    proba = calibrated.predict_proba(X[:30])
    assert proba.shape == (30, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    conformal = ConformalClassifier(base, alpha=0.1, cv=3).fit(X, y)
    sets = conformal.predict_sets(X[:30])
    assert sets.shape == (30, 3)
    assert sets.sum(axis=1).min() >= 1
    boosted = LogOddsBoostingClassifier(
        base, cv=3, max_iter=50).fit(X, y)
    assert "boost" in boosted.gate_
    proba = boosted.predict_proba(X[:30])
    assert proba.shape == (30, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_metrics_and_reliability():
    X, y, _ = make(k=3, seed=1)
    proba = stub().fit(X, y).predict_proba(X)
    metrics = classification_metrics(y, proba)
    assert metrics["log_loss"] > 0
    assert 0 <= metrics["ece"] <= 1
    assert metrics["auc_ovr"] > 0.9
    table = reliability_table(y, proba)
    assert "top" in set(table["class"].astype(str))
    assert auc_ovr(y, proba) == pytest.approx(metrics["auc_ovr"])


@pytest.mark.parametrize("method", ["temperature", "vector",
                                    "dirichlet", "auto"])
def test_calibration_multiclass(method):
    X, y, _ = make(k=3, seed=1)
    proba = stub().fit(X, y).predict_proba(X)
    calibrator = fit_calibrator(y, proba, method=method)
    calibrated = calibrator.transform(proba)
    assert calibrated.shape == proba.shape
    assert np.allclose(calibrated.sum(axis=1), 1.0)


@pytest.mark.parametrize("method", ["platt", "isotonic", "auto"])
def test_calibration_binary(method):
    X, y, _ = make(k=2, seed=2)
    proba = stub().fit(X, y).predict_proba(X)
    calibrator = fit_calibrator(y, proba, method=method)
    assert calibrator.transform(proba).shape == proba.shape


def test_calibrated_classifier_oof_honest():
    X, y, _ = make(k=3, seed=1)
    model = CalibratedClassifier(stub()).fit(X, y)
    assert model.calibrator_.method in (
        "temperature", "vector", "dirichlet")
    assert model.oof_metrics_["calibrated"]["log_loss"] < \
        model.oof_metrics_["raw"]["log_loss"]
    assert model.predict_proba(X).shape == (len(y), 3)


@pytest.mark.parametrize("k", [2, 3, 10])
def test_logodds_boosting_gate(k):
    X, y, _ = make(k=k, seed=k)
    model = LogOddsBoostingClassifier(stub(), max_iter=100).fit(X, y)
    assert model.gate_["boost"]
    assert model.gate_["boosted_oof_log_loss"] < \
        model.gate_["base_oof_log_loss"]
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), k)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_logodds_boosting_self():
    X, y, _ = make(k=2, seed=2)
    model = LogOddsBoostingClassifier(stub(), residual="self").fit(X, y)
    assert "boost" in model.gate_
    # Reason must agree with the verdict: shrinkage 0 is a refusal
    # even when softmax(log(p)) differs from p by floating point.
    assert ("improves" in model.gate_["reason"]) == \
        model.gate_["boost"]
    assert model.predict_proba(X).shape == (len(y), 2)


def test_hgb_classifier_binary_and_offset():
    X, y, _ = make(k=2, seed=2)
    model = HGBClassifier(max_iter=50).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.9
    offset = np.zeros(len(y))
    corrected = HGBClassifier(max_iter=50).fit(
        X, y, init_offset=offset)
    assert corrected.model_state_["init"] == 0.0
    with pytest.raises(ValueError, match="binary"):
        HGBClassifier().fit(X, np.arange(len(y)) % 3)


def test_caruana_classifier():
    X, y, _ = make(k=3, seed=1)
    model = CaruanaClassifier([
        ("stub", stub()),
        ("warm", KogumoClassifier(
            backend=StubClassifierBackend(temperature=2.0))),
    ]).fit(X, y)
    assert sum(model.weights_.values()) == pytest.approx(1.0)
    assert model.predict_proba(X).shape == (len(y), 3)
    auc_model = CaruanaClassifier(
        [("stub", stub())], metric="auc").fit(X, y)
    assert auc_model.weights_["stub"] == 1.0


@pytest.mark.parametrize("method", ["aps", "raps"])
def test_conformal_sets_coverage(method):
    X, y, _ = make(n=1500, k=3, seed=1)
    model = ConformalClassifier(stub(), alpha=0.1,
                                method=method).fit(X, y)
    sets = model.predict_sets(X)
    coverage = sets[np.arange(len(y)), y].mean()
    assert coverage >= 0.85
    assert sets.sum(axis=1).min() >= 1
    labels = model.predict_set_labels(X[:5])
    assert all(len(row) >= 1 for row in labels)
    scores = conformal_scores(y, model.oof_proba_, method=method)
    assert conformal_quantile(scores, 0.1) > 0
    assert conformal_sets(model.oof_proba_, model.quantile_,
                          method=method).shape == (len(y), 3)


def test_threshold_cost_decision_curve():
    X, y, _ = make(k=2, seed=2)
    proba = stub().fit(X, y).predict_proba(X)
    for criterion in ("youden", "f1", "cost"):
        result = threshold_tune(y, proba, criterion=criterion,
                                cost_fn=5.0)
        assert 0.0 <= result["threshold"] <= 1.0
        assert result["tp"] + result["fn"] == int((y == 1).sum())
    curve = decision_curve(y, proba)
    assert {"threshold", "net_benefit", "treat_all",
            "treat_none"}.issubset(curve.columns)
    costs = np.array([[0.0, 1.0], [5.0, 0.0]])
    decisions = expected_cost_predict(proba, costs)
    assert set(np.unique(decisions)).issubset({0, 1})


def test_imbalance_helpers():
    y = np.array([0] * 90 + [1] * 10)
    weights = class_weights(y, mode="balanced")
    assert weights[1] > weights[0]
    proba = np.tile([0.9, 0.1], (5, 1))
    corrected = prior_correction(proba, [0.9, 0.1], [0.5, 0.5])
    assert np.allclose(corrected, 0.5)
    idx = balanced_context_indices(y, random_state=0)
    assert np.bincount(y[idx]).tolist() == [10, 10]


def test_explainability():
    X, y, _ = make(k=3, seed=1)
    model = stub().fit(X, y)
    importance = permutation_importance_classifier(
        model, X, y, n_repeats=2)
    assert importance["log_loss_increase"].max() > 0
    pdp = partial_dependence_classifier(model, X, 0, grid_size=5)
    assert set(pdp["class"]) == {0, 1, 2}
    assert pdp.groupby("value")["mean_probability"].sum().sub(1).abs(
    ).max() < 0.05


def test_finetune_and_diet_tiny():
    torch = pytest.importorskip("torch")
    from kogumo.model import NanoKumoClassifier

    X, y, centers = make(n=240, k=3, seed=3, d=4)
    model = NanoKumoClassifier(config="atto")
    _, history = finetune_classifier(
        model, X, y, epochs=1, iters_per_epoch=1, context_size=96,
        query_size=32, lr=1e-4)
    assert len(history["val_log_loss"]) == 2
    assert history["best_val_log_loss"] == min(history["val_log_loss"])

    rng = np.random.default_rng(0)
    tables = []
    for t in range(6):
        yy = rng.integers(0, 3, 160)
        XX = centers[yy] + rng.normal(size=(160, 4)) + t * 0.05
        frame = pd.DataFrame(XX, columns=list("abcd"))
        frame["target"] = yy
        tables.append(frame)
    diet_model = NanoKumoClassifier(config="atto")
    _, diet_history = diet_classifier(
        diet_model, tables, steps=2, eval_every=1, context_size=96,
        query_size=32, lr=1e-4)
    assert diet_history["best_val_log_loss"] == min(
        diet_history["val_log_loss"])
    assert diet_history["config"]["n_validation_tables"] == 1
    _ = torch


@pytest.mark.skipif(
    not os.environ.get("KOGUMO_CLS_ATTO_WEIGHTS"),
    reason="set KOGUMO_CLS_ATTO_WEIGHTS to cached atto safetensors")
def test_real_atto_finetune_and_diet_smoke():
    from kogumo.model import NanoKumoClassifier

    X, y, centers = make(n=240, k=3, seed=3, d=4)
    model = NanoKumoClassifier(
        config="atto",
        checkpoint=os.environ["KOGUMO_CLS_ATTO_WEIGHTS"])
    _, history = finetune_classifier(
        model, X, y, epochs=1, iters_per_epoch=1, context_size=96,
        query_size=32, lr=1e-4)
    assert history["best_val_log_loss"] == min(
        history["val_log_loss"])
    rng = np.random.default_rng(0)
    tables = []
    for t in range(6):
        yy = rng.integers(0, 3, 160)
        XX = centers[yy] + rng.normal(size=(160, 4)) + t * 0.05
        frame = pd.DataFrame(XX, columns=list("abcd"))
        frame["target"] = yy
        tables.append(frame)
    diet_model = NanoKumoClassifier(
        config="atto",
        checkpoint=os.environ["KOGUMO_CLS_ATTO_WEIGHTS"])
    _, diet_history = diet_classifier(
        diet_model, tables, steps=2, eval_every=1, context_size=96,
        query_size=32, lr=1e-4)
    assert diet_history["best_val_log_loss"] == min(
        diet_history["val_log_loss"])


def test_hgb_classifier_parity_fixture():
    # Shared fixture with the R package: identical data and defaults
    # must give identical log-odds scores from the one C++ core.
    from pathlib import Path

    fixtures = Path(__file__).parent / "fixtures"
    X = np.loadtxt(fixtures / "hgb_clf_fixture_x.csv", delimiter=",")
    y = np.loadtxt(fixtures / "hgb_clf_fixture_y.csv", delimiter=",")
    expected = np.loadtxt(fixtures / "hgb_clf_fixture_pred.csv",
                          delimiter=",")
    pred = HGBClassifier().fit(X, y).decision_function(X)
    assert np.max(np.abs(pred - expected)) < 1e-9
