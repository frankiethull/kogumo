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
Classification uses the same backbone with the upstream 10-class
head (num_classes=10, upstream model.py:166-167) in
``NanoKumoClassifier`` below; binary is the K=2 special case and the
public API caps K at 10. Nano and atto classification weights are
published on Hugging Face and download by default.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import torch
from torch import Tensor
from torch.nn import ModuleDict

from sdm import Recipe, Stype, TableTensor, Task, TaskLike
from sdm.cache import Cache
from sdm.models import ECOC, ICLModel
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.recipe import default_recipe as _upstream_recipe

from kogumo.config import (DEFAULT_CONFIG, HF_CLASSIFICATION_REPOS,
                           HF_CLASSIFICATION_REVISIONS, HF_REPOS,
                           HF_REVISIONS, MAX_CLASSES,
                           MODEL_KWARGS_NANO, NUM_QUANTILES)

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


def _load_checkpoint_state(path: str):
    """Load a .pt payload or .safetensors file into a state dict.

    Returns ``(state, metadata)``. Safetensors metadata carries the
    published config/task/num_classes strings; .pt payloads carry
    them as top-level keys beside ``model``.
    """
    if str(path).endswith(".safetensors"):
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(path, framework="pt") as handle:
            metadata = dict(handle.metadata() or {})
        return load_file(path), metadata
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt:
        metadata = {k: ckpt[k] for k in ("config", "task", "num_classes")
                    if k in ckpt}
        return ckpt["model"], metadata
    return ckpt, {}


def _hf_download(repo_id: str, filename: str, revision: str | None = None,
                 local_only: bool = False) -> str:
    from huggingface_hub import hf_hub_download

    # hub>=2.x renamed local_only -> local_files_only; be adaptive.
    import inspect

    kw: dict[str, Any] = {}
    params = inspect.signature(hf_hub_download).parameters
    if revision is not None:
        kw["revision"] = revision
    if "local_files_only" in params:
        kw["local_files_only"] = local_only
    elif "local_only" in params:
        kw["local_only"] = local_only
    return hf_hub_download(repo_id=repo_id, filename=filename, **kw)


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
        revision: str | None = None,
        device: torch.device | str | None = None,
        local_only: bool = False,
    ) -> "NanoKumoTabular":
        """Load a published checkpoint from Hugging Face Hub.

        Downloads ``filename`` from ``repo_id`` (cached by
        huggingface_hub), infers the tier config from checkpoint
        metadata when ``config`` is not given, and returns an
        eval-mode model. ``model.safetensors`` and ``model.pt`` are
        both accepted. A published tier repo with no explicit
        ``revision`` downloads at its pinned revision
        (``HF_REVISIONS``).
        """
        if revision is None:
            for tier, repo in HF_REPOS.items():
                if repo_id == repo:
                    revision = HF_REVISIONS[tier]
                    break
        path = _hf_download(repo_id, filename, revision, local_only)
        _, metadata = _load_checkpoint_state(path)
        cfg = config or metadata.get("config") or DEFAULT_CONFIG
        obj = cls(config=cfg, device=device)
        obj.load_checkpoint(path)
        obj.hf_repo_id = repo_id  # type: ignore[attr-defined]
        obj.hf_filename = filename  # type: ignore[attr-defined]
        obj.hf_revision = revision  # type: ignore[attr-defined]
        return obj

    def load_checkpoint(self, path: str) -> None:
        state, _ = _load_checkpoint_state(path)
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


def build_classifier(
    config: str = "nano",
    num_classes: int = MAX_CLASSES,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> _KumoTabular:
    """Backbone with the 10-class head (shrunk Kumo Tabular Small)."""
    if not 2 <= num_classes <= MAX_CLASSES:
        raise ValueError(
            f"num_classes must be in [2, {MAX_CLASSES}], got {num_classes}")
    return _KumoTabular(
        num_classes=num_classes,
        num_quantiles=0,
        device=device,
        dtype=dtype,
        **MODEL_KWARGS_NANO[config],
    )


def cross_entropy_loss(logits: Tensor, codes: Tensor,
                       class_weights: Tensor | None = None) -> Tensor:
    """Mean cross-entropy of [n, K] logits against integer codes."""
    import torch.nn.functional as F

    return F.cross_entropy(
        logits.float(), codes.long(), weight=class_weights)


class NanoKumoClassifier(ICLModel):
    """Classification nano wrapper: 10-class head, sdm fit/predict.

    Mirrors ``NanoKumoTabular`` for ``Task.classification``: context
    labels arrive as a categorical target column, the recipe shuffles
    categories per estimator and softmaxes averaged logits, and the
    output table carries one probability column per context class.
    K is capped at ``MAX_CLASSES`` (10) by the public API; the ECOC
    wrapper is kept for upstream parity but kogumo classification
    checkpoints are trained for at most 10 labels, so ECOC paths are
    not a supported kogumo feature.
    """

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset({Stype.numerical})
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset({Stype.categorical})
    supports_multi_target: ClassVar[bool] = False
    supports_context_only_columns: ClassVar[bool] = False
    supports_related_tables: ClassVar[bool] = False
    _supports_offload: ClassVar[bool] = True
    attention_groups: ClassVar[tuple[str, ...]] = ("icl", "row_embedding")
    paper: ClassVar[str] = "https://arxiv.org/abs/2611.23001"

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = Task.classification,
        config: str = "nano",
        num_classes: int = MAX_CLASSES,
        checkpoint: str | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(task=task)
        self.config_name = config
        self.num_classes = num_classes
        self.ecoc = ECOC(max_classes=MAX_CLASSES)
        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for t in self.tasks:
            self.models[t] = build_classifier(config, num_classes,
                                              device=device)
        if checkpoint is not None:
            self.load_checkpoint(checkpoint)
        self.eval()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str | None = None,
        filename: str = "model.safetensors",
        *,
        config: str = "nano",
        revision: str | None = None,
        device: torch.device | str | None = None,
        local_only: bool = False,
    ) -> "NanoKumoClassifier":
        """Load published classification weights from Hugging Face.

        Defaults to the tier's classification repo at its pinned
        revision, ``model.safetensors`` (exact float32 mirror of
        ``model.pt``; both filenames load). Nano and atto are both
        published.
        """
        if repo_id is None:
            if config not in HF_CLASSIFICATION_REVISIONS:
                raise ValueError(
                    f"no published classification checkpoint for "
                    f"{config!r}: classification tiers are 'nano' "
                    "and 'atto', both published; pass repo_id= for "
                    "a custom checkpoint repo")
            repo_id = HF_CLASSIFICATION_REPOS[config]
            if revision is None:
                revision = HF_CLASSIFICATION_REVISIONS[config]
        path = _hf_download(repo_id, filename, revision, local_only)
        _, metadata = _load_checkpoint_state(path)
        cfg = metadata.get("config") or config
        num_classes = int(metadata.get("num_classes") or MAX_CLASSES)
        obj = cls(config=cfg, num_classes=num_classes, device=device)
        obj.load_checkpoint(path)
        obj.hf_repo_id = repo_id  # type: ignore[attr-defined]
        obj.hf_filename = filename  # type: ignore[attr-defined]
        obj.hf_revision = revision  # type: ignore[attr-defined]
        return obj

    def load_checkpoint(self, path: str) -> None:
        state, _ = _load_checkpoint_state(path)
        state = {
            k.replace(".sdpa.query_scaling.", ".query_scaling."): v
            for k, v in state.items()
        }
        self.models[Task.classification].load_state_dict(state)  # type: ignore[attr-defined]

    def default_recipe(self) -> Recipe:
        import sdm.processing as sp

        recipe = _upstream_recipe()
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
        from functools import partial

        if x_query is None and x_context is not None:
            x = x_context.numerical
        elif x_context is None and x_query is not None:
            x = x_query.numerical
        else:
            assert x_context is not None and x_query is not None
            x = torch.cat([x_context.numerical, x_query.numerical], dim=-2)
        if y_context is not None and y_context.categorical.size(-1) > 0:
            y = y_context.categorical.code.squeeze(-1)
            classes = y_context.categorical.categories[0]
        else:
            assert cache is not None
            classes = cache["classes"]
            y = x.new_empty((*x.size()[:-2], 0), dtype=torch.int64)
        if len(classes) > MAX_CLASSES:
            raise ValueError(
                f"kogumo classification supports at most {MAX_CLASSES} "
                f"classes, got {len(classes)}")
        out = self.ecoc(
            model=partial(self._call_model, Task.classification),
            x=x,
            y=y,
            num_classes=len(classes),
            num_members=x.size(0) if x.dim() > 2 else 1,
            cache=cache,
            generator=generator,
            categorical_mask=categorical_mask,
            offload=offload,
        )
        if cache is not None and cache.is_replaying:
            columns = cache["class_columns"]
        else:
            columns = tuple(str(i) for i in classes.tolist())
        if cache is not None and cache.is_recording:
            cache["class_columns"] = columns
        return TableTensor(
            columns={Stype.numerical: columns}, numerical=out)

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(config={self.config_name!r}, "
                f"classes<={self.num_classes})")



def save_checkpoint(model: Any, path: str) -> str:
    """Save model weights in the checkpoint format loaders expect.

    Accepts a ``NanoKumoTabular``, a ``NanoKumoClassifier``, or a
    fitted estimator wrapping one. Writes ``{"model": state_dict,
    "config": tier, "task": ...}`` with CPU tensors, matching the
    ``load_checkpoint`` methods and the ``checkpoint=`` arguments.
    Use after fine-tuning or diet training to persist adapted
    weights. Returns ``path``.
    """
    inner = getattr(model, "model_", model)
    if isinstance(inner, NanoKumoClassifier):
        task = Task.classification
    elif isinstance(inner, NanoKumoTabular):
        task = Task.regression
    else:
        raise TypeError(
            "save_checkpoint expects a NanoKumoTabular, a "
            "NanoKumoClassifier, or a fitted estimator wrapping one, "
            f"got {type(model).__name__}"
        )
    state = {
        k: v.detach().cpu()
        for k, v in inner.models[task].state_dict().items()
    }
    torch.save({"model": state, "config": inner.config_name,
                "task": str(task)}, path)
    return path
