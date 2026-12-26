# SPDX-License-Identifier: Apache-2.0
"""Stage-3 diet training smoke example on a synthetic table family.

SMOKE TEST ONLY. This builds a random-init zepto (no pretrained
weights, no download), a synthetic family of related tables, and
runs a few diet steps at small context/query sizes so it finishes
quickly on CPU. It proves the plumbing: mixed donor context,
held-out-table validation, pinball selection, history, and saving.
It does not measure a diet gain. A real diet starts from a
published checkpoint, uses tens to hundreds of real tables that
share a schema, and runs the recommended defaults (full
fine-tuning, lr=1e-4, steps=450, context_size=1024,
query_size=256, donor_frac=0.5), judged on whole tables held out
of training and dose selection. See the Stage-3 section of
python/README.md for the recipe, evidence, and kill criteria.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kogumo import NanoKumoTabular, diet_train, save_checkpoint


def make_family(n_tables=12, n_rows=240, seed=0):
    """Synthetic family: one table per site, shared schema.

    `spec` is a static per-table column (constant inside a table,
    like capacity or coordinates). It only carries signal under
    mixed donor context, where donor blocks make it vary inside
    the context. That is the mechanism this example exercises.
    """
    rng = np.random.default_rng(seed)
    tables = []
    for t in range(n_tables):
        level = rng.normal(scale=2.0)
        spec = float(t)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        y = level + 0.3 * spec + 2 * x1 - x2 + rng.normal(
            scale=0.3, size=n_rows)
        tables.append(pd.DataFrame(
            {"x1": x1, "x2": x2, "spec": spec, "target": y}))
    return tables


def main():
    torch.manual_seed(0)
    # Random-init zepto on purpose: no download, labeled smoke.
    # Real use: NanoKumoTabular.from_pretrained(
    #     "Nanite-Labs/nanites-kogumo-zepto-tabular", "model.pt")
    # or KogumoRegressor(tier="zepto").diet(tables, ...).
    model = NanoKumoTabular(config="zepto", device="cpu")

    tables = make_family()
    train_tables, validation_tables = tables[:9], tables[9:]

    # Steps and episode sizes are shrunk for a quick smoke run.
    # The recommended real setup is the diet_train default:
    # lr=1e-4, steps=450, context_size=1024, query_size=256,
    # donor_frac=0.5, eval_every=50.
    model, hist = diet_train(
        model, train_tables, target="target",
        validation_tables=validation_tables,
        static_cols=["spec"],
        lr=1e-4, steps=6, eval_every=3,
        context_size=128, query_size=32, donor_frac=0.5, seed=0)

    print("smoke diet on random-init zepto, synthetic family")
    print(f"validation tables: {len(validation_tables)} held out, "
          f"{len(train_tables)} trained on")
    print(f"val pinball by step: "
          f"{list(zip(hist['val_steps'], [round(v, 4) for v in hist['val_pinball']]))}")
    print(f"initial {hist['initial_val_pinball']:.4f}  "
          f"best {hist['best_val_pinball']:.4f} at step "
          f"{hist['best_step']}")
    assert np.all(np.isfinite(hist["val_pinball"]))
    assert hist["best_val_pinball"] <= hist["initial_val_pinball"]

    # Persist adapted weights. In real use, save to a new path,
    # never over the base checkpoint, and reload through
    # KogumoRegressor(tier="zepto", checkpoint=path) with context
    # rows from a new table of the same family.
    with tempfile.TemporaryDirectory() as tmp:
        path = save_checkpoint(model, str(Path(tmp) / "diet.pt"))
        print(f"saved adapted weights to {path} (temporary)")


if __name__ == "__main__":
    main()
