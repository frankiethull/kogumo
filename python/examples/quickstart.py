# SPDX-License-Identifier: Apache-2.0
"""Quickstart: scikit-learn interface on the diabetes dataset.

Install from the repository (see python/README.md), then run this file.
Weights download from Hugging Face on first use and cache locally.

use() and fit() are the same operation: no parameters are trained, the
labeled rows become in-context examples for the pretrained checkpoint.
fit() is the name scikit-learn tooling calls.
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from kogumo import KogumoRegressor

data = load_diabetes(as_frame=True).frame
X = data.drop(columns="target")
y = data["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

model = KogumoRegressor(tier="zepto", num_estimators=8, random_state=0)
model.use(X_train, y_train)

pred = model.predict(X_test)
q = model.predict_quantiles(X_test)  # [n_test, 99], levels 0.01..0.99
rmse = float(np.sqrt(np.mean((pred - y_test.to_numpy()) ** 2)))
coverage = float(
    np.mean((y_test.to_numpy() >= q[:, 9]) & (y_test.to_numpy() <= q[:, 89]))
)
print(f"diabetes RMSE(median) = {rmse:.2f}  (target std = {y_test.std():.2f})")
print(f"P10-P90 coverage = {coverage:.3f} (nominal 0.80)")
print("quantile shape:", q.shape)
