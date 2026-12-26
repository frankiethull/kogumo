# SPDX-License-Identifier: Apache-2.0
"""Stage-3 diet training: adapt a checkpoint to a family of tables.

Pretraining teaches kogumo general tabular structure from synthetic
tables. A stage-3 diet continues training a checkpoint on many related
real tables that share a schema (stations in a bike-share system,
survey areas in a census release, stores in a retail chain), so the
checkpoint specializes to that family while staying a general
in-context model for new tables from the same family.

Recommended setup, from the package experiments (bike-share stations
with a held-out city, and census survey areas with held-out states;
see the README):

  * Many tables, not one. Tens of tables minimum, hundreds is better.
    Hold out whole tables for validation; row-level splits leak table
    identity and flatter the result.
  * Full fine-tuning at a strong dose: ``lr=1e-4``, ``steps=450``.
    Gentle rates around 1e-6 to 2e-6 move the checkpoint too little to
    matter; 1e-3 breaks it. Dose is family-dependent, so validate
    ``lr`` on held-out tables before trusting a diet, and check a
    generic task before and after if forgetting matters to you.
  * Mixed donor context. Static per-table specs (coordinates,
    capacity, region codes) are constant inside one table, and
    constant columns carry no signal. Each training episode therefore
    mixes context rows from the target table with donor blocks from
    other tables (``donor_frac=0.5``), so specs vary inside the
    context and the model can learn to use them.
  * Normalized pinball loss and validation selection on held-out
    tables, so tables with larger target scale do not dominate.
  * Optional multi-seed soup (``n_seeds>1``): train several seeds and
    average the weights. In experiments the soup beat every single
    seed and captured most of the prediction-averaging gain in one
    checkpoint.

Honest limits: gains at the recommended dose were real but modest
(held-out-table pinball improvements in the third decimal on census
areas, larger on bike-share stations), aggregate totals over a whole
held-out city did not improve in the bike test, and static specs
helped on census areas while tying a no-specs ablation on bike
stations. A diet is a specialization step with a validation gate, not
a guarantee.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch

from kogumo.model import NanoKumoTabular, pinball_loss

# Shared defaults, mirrored in R (kogumo_diet). Change both together.
DIET_DEFAULTS = {
    "lr": 1e-4,
    "steps": 450,
    "context_size": 1024,
    "query_size": 256,
    "donor_frac": 0.5,
    "val_table_frac": 0.2,
    "eval_every": 50,
    "seed": 0,
    "n_seeds": 1,
    "temporal": False,
    "weight_decay": 0.0,
}


def _normalize_table(table, target, feature_names):
    """Return (X float64 ndarray, y float64 ndarray, names list)."""
    if isinstance(table, tuple) and len(table) == 2:
        X, y = table
        if isinstance(X, pd.DataFrame):
            names = [str(c) for c in X.columns]
            matrix = X.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        else:
            matrix = np.asarray(X, dtype=np.float64)
            names = feature_names or [f"x{i}" for i in range(matrix.shape[1])]
        values = np.asarray(y, dtype=np.float64).ravel()
    elif isinstance(table, pd.DataFrame):
        if target not in table.columns:
            raise ValueError(
                f"table is missing target column {target!r}; "
                f"columns are {list(table.columns)}"
            )
        frame = table.drop(columns=[target])
        names = [str(c) for c in frame.columns]
        matrix = frame.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        values = pd.to_numeric(table[target], errors="raise").to_numpy(dtype=np.float64)
    else:
        raise ValueError(
            "each table must be a DataFrame containing the target column "
            "or an (X, y) tuple"
        )
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise ValueError("each table needs a 2d feature matrix with >= 1 column")
    if values.shape[0] != matrix.shape[0] or values.shape[0] < 8:
        raise ValueError("each table needs >= 8 rows and len(y) == nrow(X)")
    if not np.all(np.isfinite(values)):
        raise ValueError("targets must be finite in every table")
    return matrix, values, names


def _normalize_tables(tables, target):
    tables = list(tables)
    if len(tables) < 2:
        raise ValueError("diet training needs at least 2 tables; more is better")
    normalized = []
    names = None
    for table in tables:
        matrix, values, table_names = _normalize_table(table, target, names)
        if names is None:
            names = table_names
        elif table_names != names:
            # Align DataFrame tables by column name when possible.
            if set(table_names) == set(names):
                order = [table_names.index(c) for c in names]
                matrix = matrix[:, order]
            else:
                raise ValueError(
                    f"all tables must share a schema; expected {names}, "
                    f"got {table_names}"
                )
        normalized.append((matrix, values))
    return normalized, names


def _sample_rows(rng, n, k, temporal, start=None):
    if temporal:
        if start is None:
            start = int(rng.integers(0, max(1, n - k + 1)))
        return np.arange(start, min(n, start + k))
    if k <= n:
        return rng.choice(n, size=k, replace=False)
    return rng.choice(n, size=k, replace=True)


def _episode(rng, train_tables, target_table, *, context_size, query_size,
             donor_frac, temporal, donor_pool=None):
    """One episode: mixed context (target + donor blocks), target query.

    Returns (X_context, y_context, X_query, y_query, scale). Query rows
    come only from the target table and, for iid episodes with enough
    rows, are disjoint from the target context rows. Temporal episodes
    take a contiguous target context block followed by the query block.
    """
    pool = train_tables if donor_pool is None else donor_pool
    X_t, y_t = target_table
    n_target_ctx = max(8, int(round(context_size * (1.0 - donor_frac))))
    n_donor = max(0, context_size - n_target_ctx)
    if temporal:
        need = n_target_ctx + query_size
        if len(y_t) < need:
            # Shrink proportionally for short tables, keep query last.
            query_size = max(8, len(y_t) // 4)
            n_target_ctx = max(8, len(y_t) - query_size)
            need = n_target_ctx + query_size
        start = int(rng.integers(0, max(1, len(y_t) - need + 1)))
        ctx_idx = np.arange(start, start + n_target_ctx)
        qry_idx = np.arange(start + n_target_ctx, start + need)
    else:
        if len(y_t) >= n_target_ctx + query_size:
            picked = rng.choice(len(y_t), size=n_target_ctx + query_size,
                                replace=False)
            ctx_idx, qry_idx = picked[:n_target_ctx], picked[n_target_ctx:]
        else:
            ctx_idx = _sample_rows(rng, len(y_t), n_target_ctx, False)
            qry_idx = _sample_rows(rng, len(y_t), query_size, False)
    x_parts = [X_t[ctx_idx]]
    y_parts = [y_t[ctx_idx]]
    if n_donor > 0 and len(pool) > 0:
        # Up to 4 donor blocks, so static specs take several values.
        n_blocks = min(4, len(pool))
        block = int(np.ceil(n_donor / n_blocks))
        remaining = n_donor
        donor_idx = rng.choice(len(pool), size=n_blocks,
                               replace=len(pool) < n_blocks)
        for d in donor_idx:
            if remaining <= 0:
                break
            take = min(block, remaining)
            X_d, y_d = pool[int(d)]
            rows = _sample_rows(rng, len(y_d), take, temporal)
            x_parts.append(X_d[rows])
            y_parts.append(y_d[rows])
            remaining -= take
    x_context = np.vstack(x_parts)
    y_context = np.concatenate(y_parts)
    scale = float(np.std(y_t[ctx_idx])) or 1.0
    return x_context, y_context, X_t[qry_idx], y_t[qry_idx], scale


def _to_sdm(X, y, names, device):
    import sdm

    frame = pd.DataFrame(X, columns=names)
    stypes = {c: "numerical" for c in names}
    x_table = sdm.TableTensor.from_pandas(frame, stypes=stypes, device=device)
    y_table = None
    if y is not None:
        y_frame = pd.DataFrame({"target": y})
        y_table = sdm.TableTensor.from_pandas(
            y_frame, stypes={"target": "numerical"}, device=device)
    return x_table, y_table


def _forward(model, episode, names, device, gen):
    x_context, y_context, x_query, _y_query, _scale = episode
    # Column permutation per episode: same permutation context/query.
    perm = torch.randperm(len(names), generator=gen).cpu().numpy()
    perm_names = [names[i] for i in perm]
    x_ctx, y_ctx = _to_sdm(x_context[:, perm], y_context, perm_names, device)
    x_q, _ = _to_sdm(x_query[:, perm], None, perm_names, device)
    return model(x_context=x_ctx, y_context=y_ctx, x_query=x_q,
                 num_estimators=1, generator=gen)


def _validation_pinball(model, episodes, names, device, seed):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed + 999983)
    total = 0.0
    with torch.inference_mode():
        for episode in episodes:
            out = _forward(model, episode, names, device, gen)
            y_query = torch.as_tensor(episode[3], dtype=torch.float32,
                                      device=device)
            total += float(pinball_loss(out.numerical.float(), y_query).item()) / episode[4]
    return total / max(1, len(episodes))


def _train_one(model, train_tables, val_episodes, names, *, steps, lr,
               context_size, query_size, donor_frac, temporal,
               eval_every, seed, weight_decay):
    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=weight_decay)
    val_steps: list[int] = []
    val_pinball: list[float] = []

    def evaluate(step):
        value = _validation_pinball(model, val_episodes, names, device, seed)
        val_steps.append(step)
        val_pinball.append(value)
        return value

    best = evaluate(0)
    best_step = 0
    best_state = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}
    for step in range(1, steps + 1):
        model.train()
        target = train_tables[int(rng.integers(0, len(train_tables)))]
        episode = _episode(rng, train_tables, target,
                           context_size=context_size, query_size=query_size,
                           donor_frac=donor_frac, temporal=temporal)
        out = _forward(model, episode, names, device, gen)
        y_query = torch.as_tensor(episode[3], dtype=torch.float32, device=device)
        loss = pinball_loss(out.numerical.float(), y_query) / episode[4]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            value = evaluate(step)
            if value < best:
                best, best_step = value, step
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return {"val_steps": val_steps, "val_pinball": val_pinball,
            "best_val_pinball": best, "best_step": best_step, "seed": seed}


def diet_train(
    model: NanoKumoTabular,
    tables,
    *,
    target: str = "target",
    validation_tables=None,
    static_cols=None,
    lr: float = DIET_DEFAULTS["lr"],
    steps: int = DIET_DEFAULTS["steps"],
    context_size: int = DIET_DEFAULTS["context_size"],
    query_size: int = DIET_DEFAULTS["query_size"],
    donor_frac: float = DIET_DEFAULTS["donor_frac"],
    val_table_frac: float = DIET_DEFAULTS["val_table_frac"],
    eval_every: int = DIET_DEFAULTS["eval_every"],
    seed: int = DIET_DEFAULTS["seed"],
    n_seeds: int = DIET_DEFAULTS["n_seeds"],
    temporal: bool = DIET_DEFAULTS["temporal"],
    weight_decay: float = DIET_DEFAULTS["weight_decay"],
) -> tuple[NanoKumoTabular, dict[str, Any]]:
    """Stage-3 diet-train ``model`` on a family of related tables.

    ``tables`` is a list of DataFrames sharing a schema and containing
    the ``target`` column, or a list of ``(X, y)`` tuples. Whole tables
    are held out for validation (``validation_tables`` if given, else a
    ``val_table_frac`` split by table); checkpoint selection uses
    normalized pinball on those held-out tables, evaluated at step 0,
    every ``eval_every`` steps, and at the end, so the returned weights
    are never worse on validation than the starting checkpoint.

    ``static_cols`` names per-table constant spec columns. They only
    carry signal under mixed donor context, so ``donor_frac`` must be
    positive when static columns are declared.

    Recommended setup: full fine-tuning, ``lr=1e-4``, ``steps=450``,
    context 1024 with half donor rows, query 256. Gentle rates near
    1e-6 under-dose badly and 1e-3 breaks the checkpoint in package
    experiments; validate dose on held-out tables for your family.
    ``n_seeds>1`` trains that many seeds from the same starting
    checkpoint and returns their weight average (model soup).
    ``temporal=True`` samples contiguous context blocks followed by the
    query block, for time-ordered tables.

    Returns ``(model, history)``; persist with ``save_checkpoint``.
    See the module docstring for evidence and honest limits.
    """
    if steps < 0 or eval_every < 1 or n_seeds < 1:
        raise ValueError("steps >= 0, eval_every >= 1, n_seeds >= 1 required")
    if not 0.0 <= donor_frac < 1.0:
        raise ValueError("donor_frac must be in [0, 1)")
    if static_cols and donor_frac == 0:
        raise ValueError(
            "static_cols are constant within a table and carry no signal "
            "without donor context; keep donor_frac > 0 (default 0.5)"
        )
    train_tables, names = _normalize_tables(tables, target)
    if static_cols:
        unknown = [c for c in static_cols if c not in names]
        if unknown:
            raise ValueError(f"static_cols not in table schema: {unknown}")
    if validation_tables is not None:
        val_tables, val_names = _normalize_tables(validation_tables, target)
        if val_names != names:
            raise ValueError("validation tables must share the training schema")
    else:
        if len(train_tables) < 3:
            raise ValueError(
                "splitting validation by table needs >= 3 tables; "
                "pass validation_tables explicitly for fewer"
            )
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(train_tables))
        n_val = min(len(train_tables) - 2,
                    max(1, int(round(val_table_frac * len(train_tables)))))
        val_idx = set(order[:n_val].tolist())
        val_tables = [train_tables[i] for i in sorted(val_idx)]
        train_tables = [t for i, t in enumerate(train_tables)
                        if i not in val_idx]

    # Fixed validation episodes, identical at every evaluation.
    val_rng = np.random.default_rng(seed + 7919)
    val_episodes = [
        _episode(val_rng, train_tables, table, context_size=context_size,
                 query_size=query_size, donor_frac=donor_frac,
                 temporal=temporal, donor_pool=train_tables)
        for table in val_tables
    ]

    device = next(model.parameters()).device
    seed_histories = []
    if n_seeds == 1:
        history = _train_one(
            model, train_tables, val_episodes, names, steps=steps, lr=lr,
            context_size=context_size, query_size=query_size,
            donor_frac=donor_frac, temporal=temporal, eval_every=eval_every,
            seed=seed, weight_decay=weight_decay)
        seed_histories.append(history)
        soup_val = None
    else:
        states = []
        for s in range(n_seeds):
            member = copy.deepcopy(model)
            history = _train_one(
                member, train_tables, val_episodes, names, steps=steps,
                lr=lr, context_size=context_size, query_size=query_size,
                donor_frac=donor_frac, temporal=temporal,
                eval_every=eval_every, seed=seed + s,
                weight_decay=weight_decay)
            seed_histories.append(history)
            states.append({k: v.detach().cpu().clone()
                           for k, v in member.state_dict().items()})
            del member
        soup = {}
        for key in states[0]:
            if states[0][key].is_floating_point():
                soup[key] = torch.stack([st[key].float() for st in states]).mean(0).to(states[0][key].dtype)
            else:
                soup[key] = states[0][key]
        model.load_state_dict({k: v.to(device) for k, v in soup.items()})
        model.eval()
        soup_val = _validation_pinball(model, val_episodes, names, device, seed)
        history = seed_histories[0]

    result: dict[str, Any] = {
        "val_steps": history["val_steps"],
        "val_pinball": history["val_pinball"],
        "best_val_pinball": history["best_val_pinball"],
        "best_step": history["best_step"],
        "initial_val_pinball": history["val_pinball"][0],
        "seed_histories": seed_histories,
        "soup_val_pinball": soup_val,
        "config": {
            "lr": lr, "steps": steps, "context_size": context_size,
            "query_size": query_size, "donor_frac": donor_frac,
            "val_table_frac": val_table_frac, "eval_every": eval_every,
            "seed": seed, "n_seeds": n_seeds, "temporal": temporal,
            "weight_decay": weight_decay, "target": target,
            "static_cols": list(static_cols) if static_cols else [],
            "n_train_tables": len(train_tables),
            "n_validation_tables": len(val_tables),
            "feature_names": names,
        },
    }
    return model, result
