# SPDX-License-Identifier: Apache-2.0
"""Stage-3 diet training smoke tests (CPU, zepto-sized, few steps)."""
import inspect

import numpy as np
import pandas as pd
import pytest
import torch

from kogumo import DIET_DEFAULTS, NanoKumoTabular, diet_train, finetune, save_checkpoint
from kogumo.diet import _episode, _normalize_tables


def make_family(n_tables=8, n_rows=240, seed=0):
    rng = np.random.default_rng(seed)
    tables = []
    for t in range(n_tables):
        level = rng.normal(scale=2.0)
        spec = float(t)  # static per-table spec column
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        y = level + 0.3 * spec + 2 * x1 - x2 + rng.normal(scale=0.3, size=n_rows)
        tables.append(pd.DataFrame(
            {"x1": x1, "x2": x2, "spec": spec, "target": y}))
    return tables


def test_diet_defaults_match_documented_recipe():
    # Mirrored in R kogumo_diet defaults; change both together.
    assert DIET_DEFAULTS == {
        "lr": 1e-4, "steps": 450, "context_size": 1024, "query_size": 256,
        "donor_frac": 0.5, "val_table_frac": 0.2, "eval_every": 50,
        "seed": 0, "n_seeds": 1, "temporal": False, "weight_decay": 0.0,
    }
    sig = inspect.signature(diet_train)
    for key, value in DIET_DEFAULTS.items():
        assert sig.parameters[key].default == value
    # Single-table finetune default raised from 1e-6, pinball selection.
    fsig = inspect.signature(finetune)
    assert fsig.parameters["lr"].default == 1e-5
    assert fsig.parameters["val_metric"].default == "pinball"


def test_mixed_context_static_specs_vary():
    tables, names = _normalize_tables(make_family(), "target")
    rng = np.random.default_rng(0)
    x_ctx, _y_ctx, x_q, _y_q, _scale = _episode(
        rng, tables, tables[0], context_size=128, query_size=32,
        donor_frac=0.5, temporal=False)
    spec_col = names.index("spec")
    assert x_ctx.shape[0] == 128
    # Donor blocks make the static spec take several values in context,
    # while the query stays on the target table's spec.
    assert len(np.unique(x_ctx[:, spec_col])) > 1
    assert len(np.unique(x_q[:, spec_col])) == 1


def test_diet_train_smoke_selection_and_save(tmp_path):
    torch.manual_seed(0)
    model = NanoKumoTabular(config="zepto", device="cpu")
    head_key = "models.regression.icl_block.head.0.weight"
    before = model.state_dict()[head_key].detach().clone()
    model, hist = diet_train(
        model, make_family(), static_cols=["spec"], steps=6, eval_every=3,
        context_size=128, query_size=32, lr=1e-4, seed=0)
    assert hist["val_steps"] == [0, 3, 6]
    assert all(np.isfinite(hist["val_pinball"]))
    assert hist["best_val_pinball"] == min(hist["val_pinball"])
    assert hist["best_val_pinball"] <= hist["initial_val_pinball"]
    assert hist["config"]["n_train_tables"] + hist["config"]["n_validation_tables"] == 8
    assert not torch.allclose(before, model.state_dict()[head_key])
    path = save_checkpoint(model, str(tmp_path / "diet.pt"))
    loaded = NanoKumoTabular(config="zepto", checkpoint=path, device="cpu")
    assert all(torch.equal(a, b) for a, b in zip(
        model.models["regression"].state_dict().values(),
        loaded.models["regression"].state_dict().values()))


def test_diet_train_soup_and_temporal():
    torch.manual_seed(0)
    model = NanoKumoTabular(config="zepto", device="cpu")
    model, hist = diet_train(
        model, make_family(n_tables=6, n_rows=300), steps=4, eval_every=2,
        context_size=96, query_size=24, n_seeds=2, temporal=True, seed=1)
    assert len(hist["seed_histories"]) == 2
    assert np.isfinite(hist["soup_val_pinball"])


def test_diet_train_validation_errors():
    model = NanoKumoTabular(config="zepto", device="cpu")
    with pytest.raises(ValueError, match="donor_frac"):
        diet_train(model, make_family(), static_cols=["spec"], donor_frac=0.0,
                   steps=1)
    with pytest.raises(ValueError, match="schema"):
        bad = make_family(n_tables=3)
        bad[1] = bad[1].rename(columns={"x1": "other"})
        diet_train(model, bad, steps=1)
    with pytest.raises(ValueError, match=">= 3 tables"):
        diet_train(model, make_family(n_tables=2), steps=1)


def test_regressor_diet_method(tmp_path):
    from kogumo import KogumoRegressor

    torch.manual_seed(0)
    ckpt = save_checkpoint(
        NanoKumoTabular(config="zepto", device="cpu"),
        str(tmp_path / "base.pt"))
    reg = KogumoRegressor(tier="zepto", checkpoint=ckpt, device="cpu",
                          num_estimators=1, random_state=0)
    reg.diet(make_family(), static_cols=["spec"], steps=3, eval_every=3,
             context_size=96, query_size=24)
    assert np.isfinite(reg.diet_history_["best_val_pinball"])
    tables = make_family()
    reg.use(tables[0][["x1", "x2", "spec"]], tables[0]["target"])
    pred = reg.predict(tables[0][["x1", "x2", "spec"]].iloc[:5])
    assert pred.shape == (5,) and np.all(np.isfinite(pred))
