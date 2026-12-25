# SPDX-License-Identifier: Apache-2.0
"""Fine-tune a published Kogumo checkpoint on your own labeled dataset.

Mirrors upstream TabArena fine-tuning defaults (lr=1e-6, 75 epochs x 10 iters,
context_frac=0.8, val_frac=0.2) with best-validation checkpoint selection.
For tiny datasets / small tiers, lr in [1e-6, 1e-5] and freeze="head" are
the safe starting points; validation RMSE (returned in history) guards
against overfitting. Requires network access for the checkpoint download.
"""
import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from kogumo import NanoKumoTabular, finetune, save_checkpoint

device = "cuda" if torch.cuda.is_available() else "cpu"
model = NanoKumoTabular.from_pretrained(
    "Nanite-Labs/nanites-kogumo-zepto-tabular", "model.pt", device=device
)

data = load_diabetes(as_frame=True).frame
X_pool, _y_unused = train_test_split(data, test_size=0.2, random_state=0)
X_fit, X_test = train_test_split(X_pool, test_size=0.25, random_state=0)

model, hist = finetune(
    model,
    X_fit.drop(columns="target"), X_fit["target"],
    epochs=20, iters_per_epoch=10, lr=3e-6, train_size=512,
    val_frac=0.2, freeze="none", seed=0,
)
print(f"best val RMSE during fine-tuning: {hist['best_val_rmse']:.2f}")

# Held-out read: zero-shot context = fine-tune pool, query = X_test.
import sdm

stypes = sdm.infer_stypes(X_fit.drop(columns="target"))
with torch.inference_mode():
    out = model(
        x_context=sdm.TableTensor.from_pandas(X_fit.drop(columns="target"), stypes=stypes, device=device),
        y_context=sdm.TableTensor.from_pandas(X_fit[["target"]], stypes={"target": "numerical"}, device=device),
        x_query=sdm.TableTensor.from_pandas(X_test.drop(columns="target"), stypes=stypes, device=device),
        num_estimators=8,
    )
pred = out.numerical.float().cpu().numpy().mean(axis=-1)
rmse = float(np.sqrt(np.mean((pred - X_test["target"].to_numpy()) ** 2)))
print(f"held-out RMSE after fine-tuning: {rmse:.2f}")

# Persist the adapted weights. The file loads back through
# KogumoRegressor(tier="zepto", checkpoint=path) or
# NanoKumoTabular.load_checkpoint(path).
path = save_checkpoint(model, "kogumo-zepto-finetuned.pt")
print(f"saved fine-tuned checkpoint to {path}")
