# SPDX-License-Identifier: Apache-2.0
"""Standalone library smoke tests (no network, no checkpoints on disk)."""
import numpy as np
import pandas as pd
import pytest
import torch

from kogumo import HF_REPOS, HF_REVISIONS, TIERS, NanoKumoTabular, count_params
from kogumo.model import QUANTILE_COLUMNS, build_regressor, pinball_loss


def test_param_counts():
    assert 3e6 < count_params("micro") < 4.5e6
    assert 0.1e6 < count_params("zepto") < 0.3e6
    assert 0.3e6 < count_params("atto") < 0.4e6
    assert TIERS == ("micro", "nano", "nano-v1.5", "pico", "femto", "atto", "zepto")
    assert HF_REPOS["atto"] == "Nanite-Labs/nanites-kogumo-atto-tabular"
    assert len(QUANTILE_COLUMNS) == 99


def test_nano_v15_tier_registration():
    from kogumo.sklearn_api import _CONTEXT_CAPS

    assert HF_REPOS["nano-v1.5"] == (
        "Nanite-Labs/nanites-kogumo-nano-v1.5-tabular")
    assert HF_REVISIONS["nano-v1.5"] == (
        "75051c943774bf9d87074ba5faac1d48c514ed72")
    assert _CONTEXT_CAPS["nano-v1.5"] == 16384
    assert count_params("nano-v1.5") == count_params("nano")


def test_pinball_perfect_is_zero():
    y = torch.tensor([0.0, 1.0])
    assert pinball_loss(y.unsqueeze(-1).expand(2, 99).clone(), y).item() == pytest.approx(0.0, abs=1e-6)


def test_from_pretrained_local_mock(tmp_path, monkeypatch):
    import huggingface_hub

    torch.save({"model": build_regressor("zepto").state_dict(), "config": "zepto",
                "num_quantiles": 99}, tmp_path / "model.pt")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda **kw: str(tmp_path / "model.pt"))
    m = NanoKumoTabular.from_pretrained("Nanite-Labs/nanites-kogumo-zepto-tabular", "model.pt")
    assert m.config_name == "zepto"
    assert m.hf_repo_id == "Nanite-Labs/nanites-kogumo-zepto-tabular"


def test_forward_cpu_tiny():
    import sdm

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = X[:, 0] * 2 + rng.normal(scale=0.1, size=120)
    df = pd.DataFrame(X, columns=list("abc")); df["target"] = y
    train, test = df.iloc[:90], df.iloc[90:]
    stypes = {c: "numerical" for c in "abc"}
    model = NanoKumoTabular(config="zepto", device="cpu")
    with torch.inference_mode():
        out = model(
            x_context=sdm.TableTensor.from_pandas(train.drop(columns="target"), stypes=stypes, device="cpu"),
            y_context=sdm.TableTensor.from_pandas(train[["target"]], stypes={"target": "numerical"}, device="cpu"),
            x_query=sdm.TableTensor.from_pandas(test.drop(columns="target"), stypes=stypes, device="cpu"),
            num_estimators=2,
        )
    q = out.numerical.float().cpu().numpy()
    assert q.shape[-1] == 99 and np.isfinite(q).all()
