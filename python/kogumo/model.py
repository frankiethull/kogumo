# SPDX-License-Identifier: Apache-2.0
"""Nano-Kumo regression wrapper: 99-quantile head on the upstream backbone.

Replicates the upstream regression path exactly, with 99 instead of 999
quantiles (user decision):
  * backbone `_KumoTabular` (sdm/models/kumo/tabular/model.py:306):
    RowEmbedding -> row_project -> ICLBlock; head is
    Linear(ch, 2ch) -> GELU -> Linear(2ch, out) (icl.py:58-62).
  * loss: pinball averaged over levels (train.py upstream:460-466,
    levels linspace(0.001, 0.999, 999)) -> here linspace(0.01, 0.99, 99).
  * inference recipe: target Standardize+FlipSign, output SortQuantiles
    then AverageEstimators(trim_fraction=0.2) (recipe.py upstream:49-70),
    shrunk: max 100 columns/estimator (upstream 500), RankGaussian
    max_knots 1024 (upstream 8192). Point prediction = mean over quantiles
    (matches upstream TabArena adapter benchmark/tabular/model.py:343)
    or median q050; both are reported by the eval scripts.
Classification is intentionally not wired yet (needs the 10-class head +
ECOC wrapper, upstream model.py:166-167,278-300).
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import torch
from torch import Tensor
from torch.nn import ModuleDict

from sdm import Recipe, Stype, TableTensor, Task, TaskLike
from sdm.cache import Cache
from sdm.models import ICLModel
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.recipe import default_recipe as _upstream_recipe

from kogumo.config import DEFAULT_CONFIG, MODEL_KWARGS_NANO, NUM_QUANTILES

QUANTILE_LEVELS = torch.linspace(0.01, 0.99, NUM_QUANTILES)
QUANTILE_COLUMNS = tuple(f"q{i:03d}" for i in range(1, NUM_QUANTILES + 1))


def pinball_loss(out: Tensor, y: Tensor, levels: Tensor | None = None) -> Tensor:
    """Mean pinball loss. out [..., Q], y [...]. Levels default 0.01..0.99."""
    levels = QUANTILE_LEVELS.to(out.device) if levels is None else levels
    diff = y.unsqueeze(-1) - out.float()
    return torch.maximum(levels * diff, (levels - 1) * diff).mean()


def build_regressor(
    config: str = DEFAULT_CONFIG,
    num_quantiles: int = NUM_QUANTILES,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> _KumoTabular:
    return _KumoTabular(
        num_classes=0,
        num_quantiles=num_quantiles,
        device=device,
        dtype=dtype,
        **MODEL_KWARGS_NANO[config],
    )


class NanoKumoTabular(ICLModel):
    """Regression-only nano wrapper exposing the sdm fit/predict interface."""

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset({Stype.numerical})
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset({Stype.numerical})
    supports_multi_target: ClassVar[bool] = False
    supports_context_only_columns: ClassVar[bool] = False
    supports_related_tables: ClassVar[bool] = False
    _supports_offload: ClassVar[bool] = True
    attention_groups: ClassVar[tuple[str, ...]] = ("icl", "row_embedding")
    paper: ClassVar[str] = "https://arxiv.org/abs/2611.23001"

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = Task.regression,
        config: str = DEFAULT_CONFIG,
        num_quantiles: int = NUM_QUANTILES,
        checkpoint: str | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(task=task)
        self.config_name = config
        self.num_quantiles = num_quantiles
        self.quantile_columns = tuple(
            f"q{i:03d}" for i in range(1, num_quantiles + 1)
        ) if num_quantiles != NUM_QUANTILES else QUANTILE_COLUMNS
        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for t in self.tasks:
            self.models[t] = build_regressor(config, num_quantiles, device=device)
        if checkpoint is not None:
            self.load_checkpoint(checkpoint)
        self.eval()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        filename: str = "model.pt",
        *,
        config: str | None = None,
        device: torch.device | str | None = None,
        local_only: bool = False,
    ) -> "NanoKumoTabular":
        """Load a published checkpoint from Hugging Face Hub.

        Downloads ``filename`` from ``repo_id`` (cached by huggingface_hub),
        infers the tier config from the checkpoint payload when ``config``
        is not given, and returns an eval-mode model ready for
        ``model(x_context=..., y_context=..., x_query=...)`` calls.
        Planned release repos: see WHITEPAPER.md §11 (Kogumo project).
        """
        from huggingface_hub import hf_hub_download

        # hub>=2.x renamed local_only -> local_files_only; be adaptive.
        import inspect

        kw = {}
        params = inspect.signature(hf_hub_download).parameters
        if "local_files_only" in params:
            kw["local_files_only"] = local_only
        elif "local_only" in params:
            kw["local_only"] = local_only
        path = hf_hub_download(repo_id=repo_id, filename=filename, **kw)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = config or (ckpt.get("config") if isinstance(ckpt, dict) else None) or DEFAULT_CONFIG
        obj = cls(config=cfg, device=device)
        obj.load_checkpoint(path)
        obj.hf_repo_id = repo_id  # type: ignore[attr-defined]
        obj.hf_filename = filename  # type: ignore[attr-defined]
        return obj

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        state = {
            k.replace(".sdpa.query_scaling.", ".query_scaling."): v
            for k, v in state.items()
        }
        self.models[Task.regression].load_state_dict(state)  # type: ignore[attr-defined]

    def default_recipe(self) -> Recipe:
        import sdm.processing as sp

        recipe = _upstream_recipe()
        # Shrink wide-table handling to the nano pretraining envelope and
        # cheaper rank-Gaussian knots; keep transform/trim semantics.
        for proc in recipe.features.modules():
            if isinstance(proc, sp.SelectColumns):
                proc.max_columns = 100
            if isinstance(proc, sp.RankGaussian):
                proc.max_knots = 1024
        return recipe

    def _forward(
        self,
        x_context: TableTensor | None,
        y_context: TableTensor | None,
        x_query: TableTensor | None,
        x_context_only: TableTensor | None,
        related_context_tables: Any,
        related_query_tables: Any,
        cache: Cache | None,
        generator: torch.Generator | None,
        *,
        categorical_mask: Tensor,
        offload: Any = None,
        **kwargs: Any,
    ) -> TableTensor:
        if x_query is None and x_context is not None:
            x = x_context.numerical
        elif x_context is None and x_query is not None:
            x = x_query.numerical
        else:
            assert x_context is not None and x_query is not None
            x = torch.cat([x_context.numerical, x_query.numerical], dim=-2)
        if y_context is not None and y_context.numerical.size(-1) > 0:
            y = y_context.numerical.squeeze(-1)
        else:
            assert cache is not None
            y = x.new_empty((*x.size()[:-2], 0), dtype=x.dtype)
        categorical_mask = categorical_mask.expand(*x.size()[:-2], -1)
        out = self._call_model(
            Task.regression, x=x, y=y,
            categorical_mask=categorical_mask, cache=cache, offload=offload,
        )
        return TableTensor(columns={Stype.numerical: self.quantile_columns}, numerical=out)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(config={self.config_name!r}, q={self.num_quantiles})"


def save_checkpoint(model: Any, path: str) -> str:
    """Save model weights in the checkpoint format loaders expect.

    Accepts a ``NanoKumoTabular`` or a fitted ``KogumoRegressor`` (its
    wrapped model is saved). Writes ``{"model": state_dict, "config": tier}``
    with CPU tensors, matching ``NanoKumoTabular.load_checkpoint``,
    ``from_pretrained`` config inference, and the ``checkpoint=`` argument
    of ``KogumoRegressor``. Use after ``finetune`` to persist adapted
    weights. Returns ``path``.
    """
    inner = getattr(model, "model_", model)
    if not isinstance(inner, NanoKumoTabular):
        raise TypeError(
            "save_checkpoint expects a NanoKumoTabular or a fitted "
            f"KogumoRegressor, got {type(model).__name__}"
        )
    state = {
        k: v.detach().cpu()
        for k, v in inner.models[Task.regression].state_dict().items()
    }
    torch.save({"model": state, "config": inner.config_name}, path)
    return path
