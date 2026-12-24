# SPDX-License-Identifier: Apache-2.0
"""Quickstart: run a published Kogumo checkpoint in one forward pass.

pip install kogumo  (or: pip install -e . from the repo root, plus
sdm from the pinned git URL in pyproject.toml; setuptools>=70 needed
to build sdm from source). Then:

Output is a TableTensor with 99 numerical columns q001..q099
(0.01..0.99 quantiles of the target, original target units).
Point prediction = mean or median (q050) over quantiles.
"""
import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

import sdm
from kogumo import NanoKumoTabular

# Published checkpoint (HF org nanite-labs; see model card for details).
REPO_ID = "Nanite-Labs/nanites-kogumo-micro-tabular"
FILENAME = "model.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
model = NanoKumoTabular.from_pretrained(REPO_ID, FILENAME, device=device)
model.eval()

data = load_diabetes(as_frame=True).frame
X_train, X_test = train_test_split(data, test_size=0.2, random_state=0)
stypes = sdm.infer_stypes(data.drop(columns="target"))

with torch.inference_mode():
    out = model(
        x_context=sdm.TableTensor.from_pandas(X_train.drop(columns="target"), stypes=stypes, device=device),
        y_context=sdm.TableTensor.from_pandas(X_train[["target"]], stypes={"target": "numerical"}, device=device),
        x_query=sdm.TableTensor.from_pandas(X_test.drop(columns="target"), stypes=stypes, device=device),
        num_estimators=4,
    )

q = out.numerical.float().cpu().numpy()  # [n_test, 99] quantiles q001..q099
point = np.median(q, axis=-1)
rmse = float(np.sqrt(np.mean((point - X_test["target"].to_numpy()) ** 2)))
print(f"diabetes RMSE(median-of-quantiles) = {rmse:.2f}  (mean-predictor std = {X_test['target'].std():.2f})")
print("quantile columns:", out.numerical_columns[:3], "...", out.numerical_columns[-1])
