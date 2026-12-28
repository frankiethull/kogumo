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

DEFAULT_CONFIG = "micro"
NUM_QUANTILES = 99  # q001..q099 == levels 0.01..0.99 (upstream: 999 @ 0.001..0.999)

# Classification: same shrunk Kumo Tabular Small backbone, 10-class
# head (upstream num_classes=10), binary is the K=2 special case.
# Nano classification weights are published and download by default;
# atto is still in training and remains adapter-first (local
# checkpoint or injected backend, see kogumo.classification).
MAX_CLASSES = 10
CLS_TIERS = ("nano", "atto")
# Separate Hugging Face repos for classification weights. Nano is
# live at the pinned revision below; atto is a placeholder name
# only until its checkpoint publishes.
HF_CLASSIFICATION_REPOS = {
    tier: f"Nanite-Labs/nanites-kogumo-{tier}-tabular-classification"
    for tier in CLS_TIERS
}
HF_CLASSIFICATION_REVISIONS = {
    "nano": "f1d69d8a2162b9ded55a21c81706a005ace433a4",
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
