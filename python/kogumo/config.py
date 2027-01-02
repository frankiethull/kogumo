# SPDX-License-Identifier: Apache-2.0
"""Nano configurations shrunk from upstream KumoTabular MODEL_KWARGS.

Upstream (sdm/models/kumo/tabular/model.py:25-65):
  small:  d128, emb4, icl512x12L, F32, K4, ind128  -> 27.46M cls / 28.47M reg999
  medium: d256, emb6, icl512x24L, F32, K4, ind256  -> 61.49M / 62.49M
  large:  d256, emb6, icl1024x24L, F32, K4, ind256 -> 213.67M / 215.68M

Nano keeps the identity cell_channels * num_readout_tokens == icl_channels
so no row_project layer is needed (upstream _KumoTabular, model.py:348),
and the interleaved column/row encoder layout (paper ablation: largest
single architectural gain). Parameter counts below were verified by
instantiating _KumoTabular (reg99 column).

Tier ladder:
  micro  3.67M  (pretrained + TabArena-evaluated)
  nano   2.22M  (pretrained + TabArena-evaluated)
  nano-v1.5 2.22M  (nano retrain: lr1e-3 + long-row/variability diet; same backbone)
  pico   0.72M  (pretrained + TabArena-evaluated)
  femto  0.40M  (pretrained + TabArena-evaluated, plain, no distillation)
  atto   0.35M  (pretrained with nano-teacher distillation + benchmarked)
  zepto  0.18M  (pretrained with nano-teacher distillation + benchmarked)
Goal: walk down in size until TabArena-regression performance falls off.
"""

_MICRO = dict(
    cell_channels=64, num_embedding_layers=3, num_embedding_heads=4,
    num_inducing_points=64, group_size=3, num_frequencies=16,
    num_readout_tokens=4, icl_channels=256, num_icl_layers=6,
    num_icl_heads=8, num_icl_key_value_heads_for_query=None,
)  # 3.67M @ reg99 (4.13M @ reg999, 3.63M @ cls10)
_NANO = dict(
    cell_channels=64, num_embedding_layers=3, num_embedding_heads=4,
    num_inducing_points=64, group_size=3, num_frequencies=16,
    num_readout_tokens=3, icl_channels=192, num_icl_layers=6,
    num_icl_heads=6, num_icl_key_value_heads_for_query=None,
)  # 2.22M @ reg99
_PICO = dict(
    cell_channels=48, num_embedding_layers=2, num_embedding_heads=4,
    num_inducing_points=48, group_size=3, num_frequencies=12,
    num_readout_tokens=2, icl_channels=128, num_icl_layers=4,
    num_icl_heads=4, num_icl_key_value_heads_for_query=None,
)  # 0.72M @ reg99

MODEL_KWARGS_NANO: dict[str, dict[str, int | None]] = {
    "micro": _MICRO,
    "nano": _NANO,
    "nano-v1.5": dict(_NANO),  # 2.22M (retrain alias; separate pinned repo weights)
    "pico": _PICO,
    "femto": dict(
        cell_channels=32, num_embedding_layers=2, num_embedding_heads=2,
        num_inducing_points=32, group_size=3, num_frequencies=8,
        num_readout_tokens=3, icl_channels=96, num_icl_layers=4,
        num_icl_heads=4, num_icl_key_value_heads_for_query=None,
    ),  # 0.395M @ reg99 (0.40M rounded, as published)
    "atto": dict(
        cell_channels=32, num_embedding_layers=3, num_embedding_heads=2,
        num_inducing_points=32, group_size=3, num_frequencies=8,
        num_readout_tokens=3, icl_channels=96, num_icl_layers=3,
        num_icl_heads=4, num_icl_key_value_heads_for_query=None,
    ),  # 0.35M @ reg99 (between femto 0.40M and zepto 0.18M; distilled from nano)
    "zepto": dict(
        cell_channels=32, num_embedding_layers=2, num_embedding_heads=2,
        num_inducing_points=16, group_size=3, num_frequencies=6,
        num_readout_tokens=2, icl_channels=64, num_icl_layers=3,
        num_icl_heads=4, num_icl_key_value_heads_for_query=None,
    ),  # 0.18M @ reg99
}

TIERS = tuple(MODEL_KWARGS_NANO)

HF_REPOS = {
    tier: f"Nanite-Labs/nanites-kogumo-{tier}-tabular" for tier in TIERS
}
# Regression checkpoints download at these pinned revisions, the
# same discipline classification already had: a re-pushed repo
# cannot silently swap the weights a release was tested with.
HF_REVISIONS = {
    "micro": "19595291f1c447f54a47909b4115b6d1f111b110",
    "nano": "89b3e69390dc0ab2a56d6f3000cd6a50ce9933b3",
    "nano-v1.5": "64a6116546f515d3ed640e0423e3687e993b0d56",
    "pico": "d66351fba8f9294ffc7533be38a245f021bb0193",
    "femto": "3052052eea41102e09d11cce074c1bc2485a4806",
    "atto": "43725c69beb4fdc325d7ddd0a6eaa498865cfc1c",
    "zepto": "25b2114fcfa333e30c80b9aa09bc0ed00ce04702",
}

DEFAULT_CONFIG = "micro"
NUM_QUANTILES = 99  # q001..q099 == levels 0.01..0.99 (upstream: 999 @ 0.001..0.999)

# Classification: same shrunk Kumo Tabular Small backbone, 10-class
# head (upstream num_classes=10), binary is the K=2 special case.
# Nano and atto classification weights are published and download
# by default; local checkpoints and injected backends plug into the
# same helpers (see kogumo.classification).
MAX_CLASSES = 10
CLS_TIERS = ("nano", "atto")
# Separate Hugging Face repos for classification weights. Both
# tiers are live at the pinned revisions below.
HF_CLASSIFICATION_REPOS = {
    tier: f"Nanite-Labs/nanites-kogumo-{tier}-tabular-classification"
    for tier in CLS_TIERS
}
HF_CLASSIFICATION_REVISIONS = {
    "nano": "f1d69d8a2162b9ded55a21c81706a005ace433a4",
    "atto": "fad75b175cde7a69b2775533055605abf9f3d50d",
}
PUBLISHED_CLS_TIERS = tuple(HF_CLASSIFICATION_REVISIONS)


def count_params(config: str = DEFAULT_CONFIG, num_quantiles: int = NUM_QUANTILES) -> int:
    """Instantiate the regressor on meta-free CPU and count parameters."""
    from sdm.models.kumo.tabular.model import _KumoTabular

    model = _KumoTabular(
        num_classes=0, num_quantiles=num_quantiles, **MODEL_KWARGS_NANO[config]
    )
    return sum(p.numel() for p in model.parameters())


def count_params_cls(config: str = "nano") -> int:
    """Parameter count of the 10-class classification head variant."""
    from sdm.models.kumo.tabular.model import _KumoTabular

    model = _KumoTabular(
        num_classes=MAX_CLASSES, num_quantiles=0,
        **MODEL_KWARGS_NANO[config]
    )
    return sum(p.numel() for p in model.parameters())
