# SPDX-License-Identifier: Apache-2.0
"""Generate Python reference fixture for R parity tests.
Usage: python make_parity_fixture.py <checkpoint_dir> <out_dir>
Writes fixture_x.csv, fixture_y.csv, fixture_pred_<tier>.csv,
fixture_cells.csv, fixture_rows.csv (zepto layer outputs).
"""
import os, sys
import numpy as np
import torch

ckpt_dir, out_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from kogumo.model import build_regressor  # noqa: E402

rng = np.random.default_rng(42)
n_ctx, n_q, n_col = 64, 16, 7
x = rng.normal(0, 1, (n_ctx + n_q, n_col)).astype(np.float32)
x[3, 2] = np.nan
x[70, 5] = np.nan
y = (x[:n_ctx, 0] * 1.5 - x[:n_ctx, 1]
     + rng.normal(0, .3, n_ctx)).astype(np.float32)
np.savetxt(os.path.join(out_dir, "fixture_x.csv"), x, delimiter=",",
           fmt="%.9g")
np.savetxt(os.path.join(out_dir, "fixture_y.csv"), y, delimiter=",",
           fmt="%.9g")
for tier in ["zepto", "atto", "pico", "femto", "nano", "nano-v1.5", "micro"]:
    model = build_regressor(tier)
    model.eval()
    ckpt = torch.load(os.path.join(ckpt_dir, f"{tier}.pt"),
                      map_location="cpu", weights_only=True)
    state = {k.replace(".sdpa.query_scaling.", ".query_scaling."): v
             for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    xt = torch.tensor(x).unsqueeze(0)
    yt = torch.tensor(y).unsqueeze(0)
    mask = torch.zeros(1, n_col, dtype=torch.bool)
    with torch.no_grad():
        pred = model(x=xt, y=yt, categorical_mask=mask)
        if tier == "zepto":
            cells = model.row_embedding.cell_embedding(
                x=xt, categorical_mask=mask, train_size=n_ctx)
            rows = model.row_embedding(xt, yt, mask)
            np.savetxt(os.path.join(out_dir, "fixture_cells.csv"),
                       cells[0].reshape(-1, cells.shape[-1]).numpy(),
                       delimiter=",", fmt="%.9g")
            np.savetxt(os.path.join(out_dir, "fixture_rows.csv"),
                       rows[0].numpy(), delimiter=",", fmt="%.9g")
    np.savetxt(os.path.join(out_dir, f"fixture_pred_{tier}.csv"),
               pred[0].numpy(), delimiter=",", fmt="%.9g")
    print(tier, tuple(pred.shape))
