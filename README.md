# Kogumo: a suite of little Kumo tabular foundation models

Nano-scale tabular foundation models for **regression**, shrunk from NVIDIA's
KumoTabular down to **0.18M to 3.67M parameters**. Each tier predicts 99
quantiles of the target in a single in-context forward pass, no per-dataset
training. Code and checkpoint weights are Apache-2.0. Weights were trained
from scratch on synthetic data; upstream Kumo weights are not redistributed.

This repository is a metarepo with two implementations:

- [`python/`](python/README.md): the Python package, complete.
- [`r/`](r/README.md): the R package, a full translation to torch for R,
  no Python and no reticulate. Complete, parity-tested against Python
  (max quantile difference under 1e-5 per tier).

Checkpoints live on Hugging Face:
[Little Kumo collection](https://huggingface.co/collections/Nanite-Labs/little-kumo-nano-tabular-foundation-models)
(`Nanite-Labs/nanites-kogumo-<tier>-tabular`).

## Tiers

TabArena regression subset, 13 datasets / 222 splits. Geo-mean RMSE ratio
vs RandomForest-default, lower is better, RF = 1.000.

| tier | params | geo vs RF | notes |
|---|---|---|---|
| micro | 3.67M | 0.942 | 10/13 wins |
| nano | 2.22M | 0.943 | 10/13 wins |
| pico | 0.72M | 0.974 | 8/13 wins |
| femto | 0.40M | 1.017 | 7/13 wins |
| atto (distilled) | 0.35M | 0.985 | 0.948 at recommended 8 estimators, context 16384 |
| zepto (distilled) | 0.18M | 1.025 | 1.000 at recommended 8 estimators, context 8192 |

## Python

Not yet on PyPI. Install from this repository:

```bash
pip install "kogumo @ git+https://github.com/frankiethull/kogumo.git#subdirectory=python"
```

CPU-only users can install the CPU build of torch first to avoid the
multi-GB CUDA stack: `pip install torch --index-url
https://download.pytorch.org/whl/cpu`, then the command above.

```python
import torch, sdm
from kogumo import NanoKumoTabular

device = "cuda" if torch.cuda.is_available() else "cpu"
model = NanoKumoTabular.from_pretrained(
    "Nanite-Labs/nanites-kogumo-zepto-tabular", "model.pt", device=device)
model.eval()

with torch.inference_mode():
    out = model(x_context=..., y_context=..., x_query=..., num_estimators=8)
q = out.numerical.float().cpu().numpy()   # [n_query, 99] quantiles q001..q099
point_prediction = q.mean(axis=-1)
```

Full guide, fine-tuning, and caveats: [python/README.md](python/README.md).

## R

Complete and parity-tested against Python. Install from this
repository:

```r
# install.packages("remotes")
remotes::install_github("frankiethull/kogumo", subdir = "r")
```

Full backbone and inference recipe in native R torch, plus Caruana
ensemble selection, gated residual boosting, and CQR and Mondrian
conformal calibration. Weights load as safetensors, published on
Hugging Face for all six tiers and downloaded and cached on first
use; weights_path is an optional local override. First use of torch
downloads libtorch via `torch::install_torch()`.

```r
library(kogumo)

fit <- kogumo_fit(y ~ ., data = train, tier = "zepto",
                  num_estimators = 8)
predict(fit, new_data = test, type = "numeric")
q <- predict(fit, new_data = test, type = "quantile")  # q001..q099
```

Full guide and status: [r/README.md](r/README.md).

## Source and relationship to Kumo

Kogumo is a little sibling of NVIDIA's KumoTabular: same two-stage design
(interleaved column/row table encoder, in-context transformer, quantile
head), shrunk to nano scale. Architecture and adapted code come from
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models),
Apache-2.0; see [NOTICE](NOTICE) for attribution and the change list.

## License

Apache-2.0 for code and checkpoint weights. See [LICENSE](LICENSE).
