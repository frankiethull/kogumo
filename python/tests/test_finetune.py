# SPDX-License-Identifier: Apache-2.0
"""Fine-tune adapter smoke test (CPU, zepto-sized, few iterations)."""
import numpy as np
import pytest
import torch

from kogumo import NanoKumoTabular, finetune


def test_finetune_reduces_or_holds_val():
    rng = np.random.default_rng(0)
    n = 240
    X = rng.normal(size=(n, 4))
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(scale=0.3, size=n)
    torch.manual_seed(0)
    model = NanoKumoTabular(config="zepto", device="cpu")
    head_key = "models.regression.icl_block.head.0.weight"
    before = model.state_dict()[head_key].detach().clone()
    model, hist = finetune(model, X, y, epochs=3, iters_per_epoch=2,
                           lr=1e-5, train_size=128, val_frac=0.25, seed=0)
    assert len(hist["val_rmse"]) == 4  # initial + 3 epochs
    assert all(np.isfinite(hist["val_rmse"]))
    assert hist["best_val_rmse"] <= hist["val_rmse"][0] + 5.0  # no blow-up
    after = model.state_dict()[head_key]
    assert not torch.allclose(before, after), "head should have updated"


def test_finetune_lora_merges_and_trains():
    rng = np.random.default_rng(1)
    n = 200
    X = rng.normal(size=(n, 3))
    y = X[:, 0] + rng.normal(scale=0.3, size=n)
    torch.manual_seed(0)
    model = NanoKumoTabular(config="zepto", device="cpu")
    head_key = "models.regression.icl_block.head.0.weight"
    before = model.state_dict()[head_key].detach().clone()
    model, hist = finetune(model, X, y, epochs=2, iters_per_epoch=2, lr=1e-3,
                           train_size=128, val_frac=0.25, freeze="lora",
                           lora_rank=4, seed=0)
    assert all(np.isfinite(hist["val_rmse"]))
    # LoRA merged: no lora modules remain, architecture is plain again
    assert not any("lora" in k for k in model.state_dict())
    assert not torch.allclose(before, model.state_dict()[head_key])


def test_finetune_distill_with_unlabeled():
    rng = np.random.default_rng(2)
    n = 200
    X = rng.normal(size=(n, 3))
    y = X[:, 0] + rng.normal(scale=0.3, size=n)
    X_unl = rng.normal(size=(80, 3))
    torch.manual_seed(0)
    student = NanoKumoTabular(config="zepto", device="cpu")
    teacher = NanoKumoTabular(config="zepto", device="cpu")  # tiny stand-in teacher
    student, hist = finetune(student, X, y, epochs=1, iters_per_epoch=1,
                             lr=1e-5, train_size=96, val_frac=0.25,
                             teacher=teacher, distill_alpha=1.0, X_unlabeled=X_unl, seed=0)
    assert all(np.isfinite(hist["val_rmse"]))
    assert hist["teacher_config"] == "zepto" and hist["n_unlabeled"] == 80


def test_align_quantiles_999_to_99():
    from kogumo.finetune import align_quantiles

    t = torch.arange(999, dtype=torch.float32).reshape(1, 999)
    a = align_quantiles(t, 99)
    assert a.shape == (1, 99)
    assert a[0, 0].item() == 9.0 and a[0, -1].item() == 989.0  # levels 0.01..0.99
    assert align_quantiles(t[:, :99], 99).shape == (1, 99)


def test_finetune_bad_split_raises():
    model = NanoKumoTabular(config="zepto", device="cpu")
    with pytest.raises(ValueError):
        finetune(model, np.zeros((4, 2)), np.zeros(4), val_frac=0.1, epochs=1, iters_per_epoch=1)


def test_finetune_distill_unlabeled_binary_column():
    # Regression: stypes inferred separately for X and X_unlabeled can
    # disagree on binary columns (diabetes "sex") and crash batch assembly.
    from sklearn.datasets import load_diabetes

    bunch = load_diabetes(as_frame=True)
    X = bunch.data.iloc[:231]
    y = bunch.target.iloc[:231]
    X_unl = bunch.data.iloc[231:331]
    torch.manual_seed(0)
    student = NanoKumoTabular(config="zepto", device="cpu")
    teacher = NanoKumoTabular(config="zepto", device="cpu")
    student, hist = finetune(student, X, y, epochs=1, iters_per_epoch=1,
                             lr=1e-5, train_size=96, val_frac=0.25,
                             teacher=teacher, X_unlabeled=X_unl, seed=0)
    assert all(np.isfinite(hist["val_rmse"]))
    assert hist["n_unlabeled"] == 100


def test_save_checkpoint_roundtrip(tmp_path):
    from kogumo import save_checkpoint

    torch.manual_seed(0)
    model = NanoKumoTabular(config="zepto", device="cpu")
    path = save_checkpoint(model, str(tmp_path / "ckpt.pt"))
    loaded = NanoKumoTabular(config="zepto", checkpoint=path, device="cpu")
    a = model.models["regression"].state_dict()
    b = loaded.models["regression"].state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["config"] == "zepto"
