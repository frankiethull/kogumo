# SPDX-License-Identifier: Apache-2.0
"""Scikit-learn interface for Kogumo tabular foundation models.

``KogumoRegressor`` wraps a pretrained checkpoint in the standard
estimator API so it composes with clone, cross_val_score, and pipelines:

    from kogumo import KogumoRegressor

    model = KogumoRegressor(tier="zepto", num_estimators=8)
    model.use(X_train, y_train)
    pred = model.predict(X_test)           # median of 99 quantiles
    q = model.predict_quantiles(X_test)    # [n, 99], levels 0.01..0.99

``use`` and ``fit`` are the same operation. No parameters are trained:
both store the labeled rows as in-context examples for the pretrained
model. ``fit`` is the canonical scikit-learn name and is what clone,
cross-validation, and pipelines call. ``use`` is the honest name for
what actually happens with a pretrained foundation model.

Features must be numerical. NaN in X is allowed (the inference recipe
handles missing values); NaN or inf in y is not.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from kogumo.config import HF_REPOS, HF_REVISIONS, TIERS
from kogumo.model import NanoKumoTabular

# Recommended context caps per tier (see python/README.md). Zepto and
# atto were benchmarked at larger contexts than the other tiers.
_CONTEXT_CAPS = {"zepto": 8192, "atto": 16384, "nano-v1.5": 16384}
_DEFAULT_CONTEXT_CAP = 4096
_QUERY_CHUNK = 1024


def _as_numeric_matrix(X, *, context: str = "X"):
    """Return (float64 ndarray [n, d], feature names or None).

    Raises ValueError naming offending columns for non-numeric data.
    NaN values pass through.
    """
    if isinstance(X, pd.DataFrame):
        names = [str(c) for c in X.columns]
        bad = []
        columns = []
        for name in X.columns:
            try:
                columns.append(
                    pd.to_numeric(X[name], errors="raise").to_numpy(dtype=np.float64)
                )
            except (ValueError, TypeError):
                bad.append(str(name))
        if bad:
            raise ValueError(
                f"{context} has non-numeric columns {bad}. Kogumo is "
                "numerical-only; encode or drop those columns first."
            )
        matrix = np.column_stack(columns) if columns else np.empty((len(X), 0))
        return matrix, names
    if isinstance(X, pd.Series):
        raise ValueError(
            f"{context} is a Series; pass a DataFrame or a 2d array instead."
        )
    try:
        matrix = np.asarray(X, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{context} could not be converted to a numeric array. "
            "Kogumo is numerical-only; encode or drop non-numeric "
            f"columns first. Original error: {exc}"
        ) from exc
    if matrix.ndim == 1:
        raise ValueError(
            f"{context} is 1d with shape {matrix.shape}; pass a 2d array "
            "with shape (n_samples, n_features), e.g. X.reshape(-1, 1) "
            "for a single feature."
        )
    if matrix.ndim != 2:
        raise ValueError(f"{context} must be 2d, got shape {matrix.shape}.")
    return matrix, None


def _as_numeric_target(y, n_samples: int) -> np.ndarray:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(
                f"y must have a single column, got shape {y.shape}."
            )
        y = y.iloc[:, 0]
    if isinstance(y, pd.Series):
        try:
            values = pd.to_numeric(y, errors="raise").to_numpy(dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"y must be numeric. Original error: {exc}") from exc
    else:
        try:
            values = np.asarray(y, dtype=np.float64).ravel()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"y must be numeric. Original error: {exc}") from exc
    if values.shape[0] != n_samples:
        raise ValueError(
            f"X and y have inconsistent lengths: {n_samples} vs "
            f"{values.shape[0]}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("y contains NaN or inf; targets must be finite.")
    return values


class KogumoRegressor(RegressorMixin, BaseEstimator):
    """Pretrained Kogumo tabular foundation model as a sklearn regressor.

    Parameters
    ----------
    tier : str, default="zepto"
        Checkpoint tier, one of "micro", "nano", "pico", "femto",
        "atto", "zepto".
    num_estimators : int, default=8
        Number of recipe estimators averaged per prediction.
    context_size : int or None, default=None
        Maximum labeled rows kept as in-context examples. None uses the
        per-tier recommended cap (zepto 8192, atto and nano-v1.5 16384, others 4096).
        When fit data exceeds the cap, the most recent rows (last rows
        in the order given) are kept.
    device : str or None, default=None
        Torch device. None means CUDA when available, else CPU.
    random_state : int or None, default=None
        Seed for the inference recipe randomness. Predictions are
        deterministic given a fixed random_state.
    checkpoint : str or None, default=None
        Path to a local checkpoint file. When given, weights load from
        disk and no Hugging Face download happens.
    point_prediction : {"median", "mean"}, default="median"
        How predict() reduces the 99 quantiles to a point prediction.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of str
        Feature names seen during fit, when X was a DataFrame.
    n_context_ : int
        Number of labeled rows kept as context after capping.
    device_ : str
        Resolved torch device.
    model_ : NanoKumoTabular
        The loaded torch module, cached after first use. Pickling a
        fitted estimator therefore carries the module and its
        weights; for joblib persistence across machines or torch
        versions, prefer storing the constructor parameters plus
        the context data and refitting, which reloads the pinned
        checkpoint.
    """

    def __init__(
        self,
        tier: str = "zepto",
        num_estimators: int = 8,
        context_size: int | None = None,
        device: str | None = None,
        random_state: int | None = None,
        checkpoint: str | None = None,
        point_prediction: str = "median",
    ) -> None:
        self.tier = tier
        self.num_estimators = num_estimators
        self.context_size = context_size
        self.device = device
        self.random_state = random_state
        self.checkpoint = checkpoint
        self.point_prediction = point_prediction

    # -- internal helpers -------------------------------------------------

    def _validate_params(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(
                f"tier must be one of {list(TIERS)}, got {self.tier!r}."
            )
        if not isinstance(self.num_estimators, (int, np.integer)) or (
            self.num_estimators < 1
        ):
            raise ValueError(
                f"num_estimators must be a positive int, got "
                f"{self.num_estimators!r}."
            )
        if self.context_size is not None and (
            not isinstance(self.context_size, (int, np.integer))
            or self.context_size < 1
        ):
            raise ValueError(
                f"context_size must be a positive int or None, got "
                f"{self.context_size!r}."
            )
        if self.point_prediction not in ("median", "mean"):
            raise ValueError(
                f"point_prediction must be 'median' or 'mean', got "
                f"{self.point_prediction!r}."
            )

    def _load_model(self, device: str) -> NanoKumoTabular:
        key = (self.tier, self.checkpoint, device)
        cached = getattr(self, "model_", None)
        if cached is not None and getattr(self, "_loaded_key", None) == key:
            return cached
        if self.checkpoint is not None:
            model = NanoKumoTabular(
                config=self.tier,
                checkpoint=str(Path(self.checkpoint)),
                device=device,
            )
        else:
            model = NanoKumoTabular.from_pretrained(
                HF_REPOS[self.tier], "model.pt", config=self.tier,
                revision=HF_REVISIONS[self.tier], device=device
            )
        model.eval()
        self.model_ = model
        self._loaded_key = key
        return model

    def _to_table(self, matrix: np.ndarray):
        import sdm

        frame = pd.DataFrame(matrix, columns=self._context_columns)
        stypes = {c: "numerical" for c in self._context_columns}
        return sdm.TableTensor.from_pandas(
            frame, stypes=stypes, device=self.device_
        )

    def _validate_query(self, X) -> np.ndarray:
        matrix, names = _as_numeric_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {matrix.shape[1]} features, but KogumoRegressor "
                f"was fitted with {self.n_features_in_} features."
            )
        fitted_names = getattr(self, "feature_names_in_", None)
        if fitted_names is not None:
            if names is None:
                warnings.warn(
                    "X does not have valid feature names, but "
                    "KogumoRegressor was fitted with feature names.",
                    UserWarning,
                    stacklevel=3,
                )
            elif names != list(fitted_names):
                raise ValueError(
                    "Feature names must match those seen during fit, in "
                    f"the same order. Fitted: {list(fitted_names)}. "
                    f"Got: {names}."
                )
        elif names is not None:
            warnings.warn(
                "X has feature names, but KogumoRegressor was fitted "
                "without feature names.",
                UserWarning,
                stacklevel=3,
            )
        return matrix

    # -- estimator API ----------------------------------------------------

    def fit(self, X, y):
        """Store labeled rows as context for in-context prediction.

        No parameters are trained. Weights load lazily here and are
        cached on the estimator for refits and prediction. Returns self.
        """
        self._validate_params()
        matrix, names = _as_numeric_matrix(X)
        if matrix.shape[0] < 2:
            raise ValueError(
                f"fit needs at least 2 labeled rows, got {matrix.shape[0]}."
            )
        if matrix.shape[1] < 1:
            raise ValueError("X must have at least 1 feature column.")
        target = _as_numeric_target(y, matrix.shape[0])

        cap = (
            int(self.context_size)
            if self.context_size is not None
            else _CONTEXT_CAPS.get(self.tier, _DEFAULT_CONTEXT_CAP)
        )
        if matrix.shape[0] > cap:
            matrix = matrix[-cap:]
            target = target[-cap:]

        self.n_features_in_ = matrix.shape[1]
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
            self._context_columns = list(names)
        else:
            if hasattr(self, "feature_names_in_"):
                del self.feature_names_in_
            self._context_columns = [
                f"x{i}" for i in range(matrix.shape[1])
            ]
        self.X_context_ = matrix
        self.y_context_ = target
        self.n_context_ = int(matrix.shape[0])
        self.context_cap_ = cap
        self.device_ = self.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model = self._load_model(self.device_)
        generator = None
        if self.random_state is not None:
            generator = torch.Generator(device=self.device_).manual_seed(
                int(self.random_state)
            )
        import sdm

        x_table = self._to_table(matrix)
        y_frame = pd.DataFrame({"target": target})
        y_table = sdm.TableTensor.from_pandas(
            y_frame, stypes={"target": "numerical"}, device=self.device_
        )
        with torch.inference_mode():
            model.fit(
                x=x_table,
                y=y_table,
                num_estimators=int(self.num_estimators),
                generator=generator,
            )
        return self

    def diet(self, tables, *, target="target", validation_tables=None,
             static_cols=None, **kwargs):
        """Stage-3 diet-train this estimator's checkpoint on many tables.

        ``tables`` is a list of DataFrames sharing a schema with the
        ``target`` column, or ``(X, y)`` tuples. Defaults are the
        experimentally recommended setup (full fine-tuning, lr=1e-4,
        450 steps, mixed donor context, held-out-table pinball
        selection); see ``kogumo.diet_train`` for guidance and limits.
        Weights are updated in place and ``diet_history_`` is stored.
        If context was already stored with use()/fit(), it is refit so
        predictions use the adapted weights; otherwise call use() next.
        Returns self.
        """
        from kogumo.diet import diet_train

        self._validate_params()
        self.device_ = getattr(self, "device_", None) or self.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model = self._load_model(self.device_)
        _, history = diet_train(
            model, tables, target=target,
            validation_tables=validation_tables, static_cols=static_cols,
            **kwargs)
        self.diet_history_ = history
        if hasattr(self, "X_context_"):
            self.fit(self.X_context_, self.y_context_)
        return self

    def use(self, X, y):
        """Use the pretrained model on labeled rows. Alias of fit().

        Nothing is trained: the labeled rows become in-context examples
        for the pretrained checkpoint. ``use`` is the honest name for
        that operation; ``fit`` exists because scikit-learn tooling
        (clone, cross_val_score, pipelines) calls it. The two are
        identical, and a used model is indistinguishable from a fitted
        one. Returns self.
        """
        return self.fit(X, y)

    def predict_quantiles(self, X) -> np.ndarray:
        """Predict 99 quantiles per row, levels 0.01..0.99 (q001..q099).

        Returns a float array of shape (n_samples, 99).
        """
        check_is_fitted(self)
        matrix = self._validate_query(X)
        chunks = []
        with torch.inference_mode():
            for start in range(0, matrix.shape[0], _QUERY_CHUNK):
                table = self._to_table(matrix[start : start + _QUERY_CHUNK])
                out = self.model_.predict(table)
                chunks.append(out.numerical.float().cpu().numpy())
        if not chunks:
            return np.empty((0, 99), dtype=np.float64)
        return np.vstack(chunks).astype(np.float64)

    def predict(self, X) -> np.ndarray:
        """Predict point values, median (default) or mean of quantiles."""
        quantiles = self.predict_quantiles(X)
        if self.point_prediction == "mean":
            return quantiles.mean(axis=-1)
        return np.median(quantiles, axis=-1)
