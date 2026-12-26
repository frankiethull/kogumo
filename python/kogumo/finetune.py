# SPDX-License-Identifier: Apache-2.0
"""Per-dataset fine-tuning adapter for Kogumo regression checkpoints.

Mirrors upstream structured-data-models' benchmark `full_finetune`
(benchmark/tabular/finetune.py) semantics, specialized to Kogumo's
single-task regression models: carve a validation split from your pooled
labeled data, repeatedly resample (context, query) batches from the rest,
train with pinball loss through the model's own inference recipe
(1 estimator), and keep the weights with the best validation metric
(pinball by default; RMSE selection can improve point error while
quantile quality worsens, measured in package experiments).

Hyperparameter guidance:
  lr=1e-5            single-table full fine-tuning default, raised from
                     1e-6 after package experiments showed 1e-6 is far
                     too gentle to move the checkpoint. Strong-dose
                     single-table tuning is untested and can hurt; the
                     validated strong dose (lr=1e-4, 450 steps) is for
                     many-table diet training, see kogumo.diet. Keep
                     validation-based checkpoint selection as the guard
                     and compare against the frozen checkpoint.
  epochs=75 x iters_per_epoch=10   (750 optimizer steps at defaults)
  train_size=10000   rows resampled per iteration (capped by your pool)
  context_frac=0.8, val_frac=0.2
  freeze="none"      train all parameters (upstream default)
  freeze="head"      only y_lin + output head (cheapest, safest on tiny data)
  freeze="icl"       only the in-context transformer stack (+ head/y_lin)
  freeze="lora"      LoRA low-rank deltas on ICL Linears (+ full head/y_lin),
                     merged back into the base weights on return; use a
                     higher lr than full FT (e.g. 1e-3), see lora_rank/alpha.
  loss_type="pinball" (default, distributional) or "mse" (point-mean only).
  Distillation: pass teacher=<larger NanoKumoTabular> to add
  distill_alpha * MSE(student quantiles, teacher quantiles) on the same
  batches (teacher sees the same labeled context, frozen, no_grad).
  With X_unlabeled=... the teacher additionally labels unlabeled rows
  (context from your labeled pool), semi-supervised fine-tuning; this is
  where distillation helps most (limited labels, abundant features).
Early stopping is implicit: best-validation weights are restored at the end.
Note each training iteration runs the full preprocessing recipe, so small
`train_size` values iterate much faster; validation uses `val_estimators`.
"""
from __future__ import annotations

import copy
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from kogumo.model import NanoKumoTabular, pinball_loss

FreezeMode = Literal["none", "head", "icl", "lora"]


class _LoRALinear(torch.nn.Module):
    """Frozen base Linear + trainable low-rank delta (merged after training)."""

    def __init__(self, base: torch.nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = torch.nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_B = torch.nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        torch.nn.init.normal_(self.lora_A, std=0.02)

    @property
    def weight(self):
        # Direct readers (attention kernels slice .weight) must see the
        # merged weight, base plus LoRA delta, not the frozen base.
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.lora_A.T @ self.lora_B.T)

    def merged(self) -> torch.nn.Linear:
        with torch.no_grad():
            self.base.weight.data += self.scale * (self.lora_B.detach() @ self.lora_A.detach())
        return self.base


def _apply_lora(model: NanoKumoTabular, rank: int, alpha: float) -> list[tuple[torch.nn.Module, str, _LoRALinear]]:
    """Wrap every Linear under icl_block (except head/y_lin) with LoRA; freeze base model."""
    net = model.models["regression"]
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped: list[tuple[torch.nn.Module, str, _LoRALinear]] = []
    targets = []
    for name, mod in net.icl_block.named_modules():
        if name.startswith("head") or name == "y_lin":
            continue
        # Only MLP Linears: SDM attention reads qkv_lin.weight directly,
        # so wrapping attention projections would break its fused paths.
        if ".mlp." in name and isinstance(mod, torch.nn.Linear):
            targets.append((name, mod))
    for name, mod in targets:
        parent = net.icl_block
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        holder = _LoRALinear(mod, rank, alpha)
        setattr(parent, parts[-1], holder)
        wrapped.append((parent, parts[-1], holder))
    head_params = list(net.icl_block.head.parameters())
    if net.icl_block.y_lin is not None:
        head_params += list(net.icl_block.y_lin.parameters())
    for p in head_params:
        p.requires_grad_(True)
    return wrapped


def _to_tables(X, y, device):
    import sdm

    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    if isinstance(y, np.ndarray):
        y = pd.Series(y.ravel(), name="target")
    elif isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0].rename("target")
    elif isinstance(y, pd.Series):
        y = y.rename("target")
    stypes = sdm.infer_stypes(X)
    return (
        sdm.TableTensor.from_pandas(X, stypes=stypes, device=device),
        sdm.TableTensor.from_pandas(y.to_frame(), stypes={"target": "numerical"}, device=device),
        stypes,
    )


def align_quantiles(t: torch.Tensor, target_q: int) -> torch.Tensor:
    """Align teacher quantiles [..., Q_t] to student levels [..., target_q].

    Identity when counts match (Kogumo tiers, all 99). Upstream KumoTabular
    teachers emit 999 levels (0.001..0.999): student level l (0.01..0.99)
    sits exactly at teacher index 10*l-1, i.e. slice [9::10]. Other counts
    fall back to nearest-index selection over the teacher's sorted levels.
    """
    q_t = t.size(-1)
    if q_t == target_q:
        return t
    if q_t == 999 and target_q == 99:
        return t[..., 9::10]
    idx = torch.linspace(0, q_t - 1, target_q, device=t.device).round().long()
    return t.index_select(-1, idx)


def _param_groups(model: NanoKumoTabular, freeze: FreezeMode) -> list[torch.nn.Parameter]:
    net = model.models["regression"]
    if freeze == "none":
        return list(model.parameters())
    if freeze == "head":
        params = list(net.icl_block.head.parameters())
        if net.icl_block.y_lin is not None:
            params += list(net.icl_block.y_lin.parameters())
        return params
    # "icl": ICL stack + head/y_lin, encoder frozen
    params = list(net.icl_block.parameters())
    return params


def _evaluate_metrics(model, x_ctx, y_ctx, x_q, y_q, num_estimators: int, generator) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        out = model(x_context=x_ctx, y_context=y_ctx, x_query=x_q,
                    num_estimators=num_estimators, generator=generator)
    quantiles = out.numerical.float()
    pred = quantiles.mean(dim=-1)  # mean over quantile columns
    target = y_q.numerical.squeeze(-1).float()
    return {
        "rmse": float((pred - target).pow(2).mean().sqrt().item()),
        "pinball": float(pinball_loss(quantiles, target).item()),
    }


def _evaluate_rmse(model, x_ctx, y_ctx, x_q, y_q, num_estimators: int, generator) -> float:
    return _evaluate_metrics(model, x_ctx, y_ctx, x_q, y_q,
                             num_estimators, generator)["rmse"]


def _teacher_aligned(teacher, xc, yc, xq, gen, target_q: int) -> torch.Tensor:
    """Teacher quantiles with student recipe randomness replayed, aligned to target_q."""
    state = gen.get_state()
    with torch.no_grad():
        t = teacher(x_context=xc, y_context=yc, x_query=xq, num_estimators=1, generator=gen)
    gen.set_state(state)
    return align_quantiles(t.numerical.float().clone(), target_q)


def finetune(
    model: NanoKumoTabular,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    *,
    epochs: int = 75,
    iters_per_epoch: int = 10,
    lr: float = 1e-5,
    train_size: int = 10_000,
    context_frac: float = 0.8,
    val_frac: float = 0.2,
    val_estimators: int = 4,
    freeze: FreezeMode = "none",
    weight_decay: float = 0.0,
    seed: int = 0,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    loss_type: Literal["pinball", "mse"] = "pinball",
    val_metric: Literal["pinball", "rmse"] = "pinball",
    teacher: NanoKumoTabular | None = None,
    distill_alpha: float = 1.0,
    X_unlabeled: pd.DataFrame | np.ndarray | None = None,
    unlabeled_iters_per_epoch: int | None = None,
) -> tuple[NanoKumoTabular, dict[str, Any]]:
    """Fine-tune ``model`` in place on one labeled dataset (regression).

    Returns ``(model, history)`` with model holding its best-validation
    weights (eval mode). ``history`` has per-epoch ``val_rmse`` and
    ``val_pinball`` (initial value first), the selected ``val_metric``,
    and its best value. Selection defaults to pinball because RMSE
    selection can worsen quantile quality. See module docstring for
    hyperparameter guidance; for many related tables use
    ``kogumo.diet_train`` instead.
    """
    if val_metric not in ("pinball", "rmse"):
        raise ValueError(f"val_metric must be 'pinball' or 'rmse', got {val_metric!r}")
    device = next(model.parameters()).device
    x_pool, y_pool, stypes = _to_tables(X, y, device)
    x_unl = None
    if X_unlabeled is not None:
        if teacher is None:
            raise ValueError("X_unlabeled requires a distillation teacher")
        import sdm as _sdm

        Xu = X_unlabeled if isinstance(X_unlabeled, pd.DataFrame) else pd.DataFrame(
            X_unlabeled, columns=[f"x{i}" for i in range(np.asarray(X_unlabeled).shape[1])]
        )
        if Xu.shape[1] != len(stypes):
            raise ValueError(
                f"X_unlabeled has {Xu.shape[1]} columns, X has {len(stypes)}"
            )
        if list(Xu.columns) != list(stypes):
            Xu = Xu.copy()
            Xu.columns = list(stypes)
        # Reuse the labeled stypes: inferring separately can disagree on
        # binary columns (categorical in one frame, numerical in the
        # other) and crash batch assembly.
        x_unl = _sdm.TableTensor.from_pandas(Xu, stypes=stypes, device=device)
    if teacher is not None:
        if next(teacher.parameters()).device != device:
            raise ValueError("teacher must be on the same device as the student model")
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    n = int(x_pool.size(0))
    gen = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=device)
    n_val = int(val_frac * n)
    if n_val < 1 or n - n_val < 2:
        raise ValueError(f"val_frac={val_frac} on n={n} rows leaves no usable split; adjust val_frac/pool size.")
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    x_tr, y_tr = x_pool[tr_idx], y_pool[tr_idx]
    x_val, y_val = x_pool[val_idx], y_pool[val_idx]
    epoch_size = min(train_size, int(x_tr.size(0)))
    n_ctx = int(context_frac * epoch_size)
    if n_ctx < 1 or epoch_size - n_ctx < 1:
        raise ValueError("context_frac splits the sampled rows into an empty context/query; pick 0<context_frac<1.")

    wrapped: list = []
    if freeze == "lora":
        wrapped = _apply_lora(model, lora_rank, lora_alpha)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = _param_groups(model, freeze)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    history: dict[str, Any] = {"val_rmse": [], "val_pinball": [],
                               "val_metric": val_metric,
                               "best_val_rmse": None,
                               "best_val_pinball": None,
                               "best_val_metric": None}
    initial = _evaluate_metrics(model, x_tr, y_tr, x_val, y_val,
                                val_estimators, gen)
    best = initial[val_metric]
    best_metrics = dict(initial)
    history["val_rmse"].append(initial["rmse"])
    history["val_pinball"].append(initial["pinball"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


    n_unl = iters_per_epoch if unlabeled_iters_per_epoch is None else unlabeled_iters_per_epoch
    for _ep in range(epochs):
        model.train()
        for _it in range(iters_per_epoch):
            row = torch.randperm(int(x_tr.size(0)), generator=gen, device=device)[:epoch_size]
            xc, yc, xq = x_tr[row[:n_ctx]], y_tr[row[:n_ctx]], x_tr[row[n_ctx:]]
            out = model(x_context=xc, y_context=yc, x_query=xq, num_estimators=1, generator=gen)
            y_q = y_tr[row[n_ctx:]].numerical.squeeze(-1).float()
            if loss_type == "mse":
                loss = F.mse_loss(out.numerical.float().mean(dim=-1), y_q)
            else:
                loss = pinball_loss(out.numerical.float(), y_q)
            if teacher is not None:
                loss = loss + distill_alpha * F.mse_loss(out.numerical.float(), _teacher_aligned(teacher, xc, yc, xq, gen, out.numerical.size(-1)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if x_unl is not None:
            for _it in range(n_unl):
                crow = torch.randperm(int(x_tr.size(0)), generator=gen, device=device)[:n_ctx]
                urow = torch.randperm(int(x_unl.size(0)), generator=gen, device=device)[: epoch_size - n_ctx]
                xc, yc, xq = x_tr[crow], y_tr[crow], x_unl[urow]
                out = model(x_context=xc, y_context=yc, x_query=xq, num_estimators=1, generator=gen)
                loss = distill_alpha * F.mse_loss(out.numerical.float(), _teacher_aligned(teacher, xc, yc, xq, gen, out.numerical.size(-1)))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        metrics = _evaluate_metrics(model, x_tr, y_tr, x_val, y_val,
                                    val_estimators, gen)
        history["val_rmse"].append(metrics["rmse"])
        history["val_pinball"].append(metrics["pinball"])
        if metrics[val_metric] < best:
            best = metrics[val_metric]
            best_metrics = dict(metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    for parent, attr, holder in wrapped:  # merge LoRA deltas, restore plain Linears
        setattr(parent, attr, holder.merged())
    model.eval()
    history["best_val_metric"] = best
    history["best_val_rmse"] = best_metrics["rmse"]
    history["best_val_pinball"] = best_metrics["pinball"]
    if teacher is not None:
        history["teacher_config"] = getattr(
            teacher, "config_name", f"{type(teacher).__name__}:{getattr(teacher, 'size', '?')}"
        )
        history["distill_alpha"] = distill_alpha
        history["n_unlabeled"] = int(x_unl.size(0)) if x_unl is not None else 0
    return model, history
